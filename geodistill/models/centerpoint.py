"""Frozen CenterPoint LiDAR teacher with a trainable geometry decoder
(Stage I of GeoDistill), plus ray-traced occupancy GT generation and the
Stage I decoder losses.
"""
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import ConfigDict
from mmdet3d.models import build_detector
from torch import nn

from geodistill.layers.heads.occ_head import OccHead_mlp

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def deco(f):
            return f
        return deco

__all__ = ['CenterPoint', 'OCC_UNKNOWN', 'OCC_FREE', 'OCC_OCCUPIED']

# Label values used by the ray-traced occupancy GT.
OCC_UNKNOWN = 255
OCC_FREE = 0
OCC_OCCUPIED = 1
# Semantic classes: 0 = free, 1..10 = nuScenes detection classes,
# 11 = generic occupied (occupied voxel outside every GT box).
OCC_GENERIC_OCCUPIED = 11


@njit(cache=True, fastmath=True)
def _raytrace_voxels(origins, points, sweep_ids,
                     x_min, y_min, z_min,
                     vxy, vz, nx, ny, nz, out):
    """Amanatides–Woo 3D DDA. Marks traversed voxels FREE and endpoints
    OCCUPIED. Endpoints take priority (occupied lock).

    out: int8 array [nz, ny, nx] pre-filled with OCC_UNKNOWN(=255 cast to int8 -1)
    Convention here uses int8 with codes:  -1=unknown, 0=free, 1=occupied
    so we don't deal with uint8 wrap. Caller converts back.
    """
    N = points.shape[0]
    inv_vxy = 1.0 / vxy
    inv_vz = 1.0 / vz
    x_max = x_min + nx * vxy
    y_max = y_min + ny * vxy
    z_max = z_min + nz * vz

    for i in range(N):
        sid = sweep_ids[i]
        ox = origins[sid, 0]
        oy = origins[sid, 1]
        oz = origins[sid, 2]
        ex = points[i, 0]
        ey = points[i, 1]
        ez = points[i, 2]

        # Filter padded points.
        if ex < -900.0:
            continue

        dx = ex - ox
        dy = ey - oy
        dz = ez - oz
        seg_len = (dx * dx + dy * dy + dz * dz) ** 0.5
        if seg_len < 1e-6:
            continue

        # Clip ray segment [0, 1] (param t) to grid AABB so we only walk inside.
        t_enter = 0.0
        t_exit = 1.0

        # X slab
        if abs(dx) < 1e-12:
            if ox < x_min or ox >= x_max:
                continue
        else:
            inv = 1.0 / dx
            t1 = (x_min - ox) * inv
            t2 = (x_max - ox) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2
        # Y slab
        if abs(dy) < 1e-12:
            if oy < y_min or oy >= y_max:
                continue
        else:
            inv = 1.0 / dy
            t1 = (y_min - oy) * inv
            t2 = (y_max - oy) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2
        # Z slab
        if abs(dz) < 1e-12:
            if oz < z_min or oz >= z_max:
                continue
        else:
            inv = 1.0 / dz
            t1 = (z_min - oz) * inv
            t2 = (z_max - oz) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2

        if t_enter >= t_exit:
            continue

        # Endpoint inside grid?
        endpoint_inside = (t_exit >= 1.0)
        if endpoint_inside:
            t_exit = 1.0

        # Entry point in world coords.
        sx = ox + dx * t_enter
        sy = oy + dy * t_enter
        sz = oz + dz * t_enter

        ix = int((sx - x_min) * inv_vxy)
        iy = int((sy - y_min) * inv_vxy)
        iz = int((sz - z_min) * inv_vz)
        if ix < 0:
            ix = 0
        elif ix >= nx:
            ix = nx - 1
        if iy < 0:
            iy = 0
        elif iy >= ny:
            iy = ny - 1
        if iz < 0:
            iz = 0
        elif iz >= nz:
            iz = nz - 1

        step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
        step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
        step_z = 1 if dz > 0 else (-1 if dz < 0 else 0)

        if step_x != 0:
            next_bx = x_min + (ix + (1 if step_x > 0 else 0)) * vxy
            t_max_x = t_enter + (next_bx - sx) / dx
            t_delta_x = vxy / abs(dx)
        else:
            t_max_x = 1e30
            t_delta_x = 1e30
        if step_y != 0:
            next_by = y_min + (iy + (1 if step_y > 0 else 0)) * vxy
            t_max_y = t_enter + (next_by - sy) / dy
            t_delta_y = vxy / abs(dy)
        else:
            t_max_y = 1e30
            t_delta_y = 1e30
        if step_z != 0:
            next_bz = z_min + (iz + (1 if step_z > 0 else 0)) * vz
            t_max_z = t_enter + (next_bz - sz) / dz
            t_delta_z = vz / abs(dz)
        else:
            t_max_z = 1e30
            t_delta_z = 1e30

        # Compute endpoint voxel index (only meaningful if endpoint_inside).
        if endpoint_inside:
            eix = int((ex - x_min) * inv_vxy)
            eiy = int((ey - y_min) * inv_vxy)
            eiz = int((ez - z_min) * inv_vz)
            if eix < 0:
                eix = 0
            elif eix >= nx:
                eix = nx - 1
            if eiy < 0:
                eiy = 0
            elif eiy >= ny:
                eiy = ny - 1
            if eiz < 0:
                eiz = 0
            elif eiz >= nz:
                eiz = nz - 1
        else:
            eix = -1
            eiy = -1
            eiz = -1

        # Walk traversed voxels, stopping before the endpoint voxel.
        while True:
            stop_now = (endpoint_inside and ix == eix and iy == eiy and iz == eiz)
            if stop_now:
                break
            # Mark FREE only if currently unknown (do not overwrite occupied).
            if out[iz, iy, ix] == -1:
                out[iz, iy, ix] = 0

            # Advance to next voxel.
            if t_max_x < t_max_y:
                if t_max_x < t_max_z:
                    if t_max_x >= t_exit:
                        break
                    ix += step_x
                    t_max_x += t_delta_x
                    if ix < 0 or ix >= nx:
                        break
                else:
                    if t_max_z >= t_exit:
                        break
                    iz += step_z
                    t_max_z += t_delta_z
                    if iz < 0 or iz >= nz:
                        break
            else:
                if t_max_y < t_max_z:
                    if t_max_y >= t_exit:
                        break
                    iy += step_y
                    t_max_y += t_delta_y
                    if iy < 0 or iy >= ny:
                        break
                else:
                    if t_max_z >= t_exit:
                        break
                    iz += step_z
                    t_max_z += t_delta_z
                    if iz < 0 or iz >= nz:
                        break

        # Mark endpoint OCCUPIED (overwrites free).
        if endpoint_inside:
            out[eiz, eiy, eix] = 1


def _normalize_lidar_detector_cfg(lidar_conf):
    """Move ``train_cfg`` / ``test_cfg`` out of ``pts_bbox_head`` so that
    ``build_detector`` accepts the config."""
    lidar_conf = dict(lidar_conf)
    pts_bbox_head = lidar_conf.get('pts_bbox_head')
    if not isinstance(pts_bbox_head, dict):
        return lidar_conf

    pts_bbox_head = dict(pts_bbox_head)
    lidar_conf['pts_bbox_head'] = pts_bbox_head
    for cfg_name in ('train_cfg', 'test_cfg'):
        cfg = pts_bbox_head.pop(cfg_name, None)
        if cfg is None or cfg_name in lidar_conf:
            continue
        if isinstance(cfg, dict) and 'pts' in cfg:
            lidar_conf[cfg_name] = ConfigDict(cfg)
        else:
            lidar_conf[cfg_name] = ConfigDict(pts=cfg)
    return lidar_conf


# ----------------------------------------------------------------------------
# Stage I decoder losses
# ----------------------------------------------------------------------------

def semantic_focal_loss(logits, targets, weights=None, gamma=2.0,
                        ignore_index=0):
    """Multi-class focal loss. logits: [B, C, L], targets: [B, L]."""
    mask = targets != ignore_index
    if mask.sum() == 0:
        return logits.sum() * 0.0

    if logits.dim() == 3:
        _, C, _ = logits.shape
        flat_mask = mask.reshape(-1)
        logits_m = logits.permute(0, 2, 1).reshape(-1, C)[flat_mask]  # [N, C]
        targets_m = targets.reshape(-1)[flat_mask]
    else:
        logits_m = logits.permute(0, 2, 1)[mask]
        targets_m = targets[mask]

    log_p = F.log_softmax(logits_m, dim=1)
    prob = log_p.exp()
    p_t = prob.gather(1, targets_m.unsqueeze(1)).squeeze(1)

    ce = F.nll_loss(log_p, targets_m, weight=weights, reduction='none')
    focal = (1 - p_t)**gamma * ce
    return focal.mean()


def dice_loss_from_prob(prob, targets, smooth=1.0):
    """Binary Dice loss from probabilities."""
    intersection = (prob * targets).sum()
    union = prob.sum() + targets.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice


def semantic_dice_loss(logits, targets, num_classes=12, smooth=1.0,
                       ignore_index=0):
    """Per-class Dice loss averaged over the classes present.

    Uses one boolean mask per class instead of a [N, C] one-hot matrix to keep
    memory low at high resolution.
    """
    mask = targets != ignore_index
    if mask.sum() == 0:
        return logits.sum() * 0.0

    if logits.dim() == 3:  # [B, C, L]
        _, C, _ = logits.shape
        flat_mask = mask.reshape(-1)
        logits_m = logits.permute(0, 2, 1).reshape(-1, C)[flat_mask]  # [N, C]
        targets_m = targets.reshape(-1)[flat_mask]  # [N]
    else:
        logits_m = logits[mask]
        targets_m = targets[mask]

    prob = F.softmax(logits_m, dim=1)  # [N, C]

    dice_sum = 0.0
    count = 0
    for c in range(num_classes):
        if c == ignore_index:
            continue
        p_c = prob[:, c]
        g_c = (targets_m == c).float()
        intersection = (p_c * g_c).sum()
        union = p_c.sum() + g_c.sum()
        if union > 0:
            dice_sum += (2.0 * intersection + smooth) / (union + smooth)
            count += 1

    if count == 0:
        return logits.sum() * 0.0
    return 1.0 - dice_sum / count


class CenterPoint(nn.Module):
    """Frozen CenterPoint LiDAR detector + trainable geometry decoder.

    Args:
        lidar_conf (dict): mmdet3d config of the CenterPoint detector.
        occ_head_conf (dict): Kwargs of :class:`OccHead_mlp` (the decoder).
        lidar_ckpt_path (str): Path of the pretrained CenterPoint weights.
    """

    def __init__(self, lidar_conf, occ_head_conf,
                 lidar_ckpt_path='pretrained/centerpoint.pth'):
        super(CenterPoint, self).__init__()
        lidar_conf = _normalize_lidar_detector_cfg(lidar_conf)
        self.centerpoint = build_detector(lidar_conf)

        lidar_params = torch.load(lidar_ckpt_path, map_location='cpu')
        self.centerpoint.load_state_dict(lidar_params['state_dict'])
        for param in self.centerpoint.parameters():
            param.requires_grad = False
        self.centerpoint.eval()

        self.occ_head = OccHead_mlp(**occ_head_conf)

    def train(self, mode=True):
        super().train(mode)
        self.centerpoint.eval()
        return self

    def extract_bev_feat(self, lidar_pts, return_lidar_feat=False):
        """Teacher BEV feature (SECONDFPN output, [B, 512, 128, 128])."""
        # Sparse convolution does not support fp16: run the teacher in fp32.
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            lidar_feat = self.centerpoint.extract_pts_feat(
                lidar_pts.squeeze(1).float(), None, None)
        bev_feat = lidar_feat[-1]
        if return_lidar_feat:
            return bev_feat, lidar_feat
        return bev_feat

    def forward(self, lidar_pts):
        bev_feat, lidar_feat = self.extract_bev_feat(
            lidar_pts, return_lidar_feat=True)
        if self.training:
            return {'occ_preds': self.occ_head(bev_feat)}
        with torch.no_grad():
            lidar_preds = self.centerpoint.pts_bbox_head(lidar_feat)
        return lidar_preds

    def get_bboxes(self, preds_dicts, img_metas=None, img=None, rescale=False):
        return self.centerpoint.pts_bbox_head.get_bboxes(
            preds_dicts, img_metas, img, rescale)

    @staticmethod
    def _pts_in_rotated_box(p_np, cx, cy, cz, bl, bw, bh, yaw):
        cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
        dx = p_np[:, 0] - cx
        dy = p_np[:, 1] - cy
        local_x = dx * cos_y - dy * sin_y
        local_y = dx * sin_y + dy * cos_y
        return ((np.abs(local_x) <= bl / 2) & (np.abs(local_y) <= bw / 2) &
                (np.abs(p_np[:, 2] - cz) <= bh / 2))

    @staticmethod
    def get_occ_gt_raytrace(lidar_pts, sweep_ids, origins,
                            point_cloud_range, voxel_size,
                            gt_boxes=None, gt_labels=None,
                            voxel_size_xy=None):
        """Build the visibility-aware occupancy target by casting a ray from
        each sweep's sensor origin to every returned point.

        Voxels traversed by a ray are FREE, the endpoint voxel is OCCUPIED and
        unobserved voxels stay UNKNOWN. With GT boxes, an occupied voxel inside
        a box gets that box's class and any other occupied voxel the generic
        occupied class.

        Args:
            lidar_pts: list[Tensor[N_b, >=3]] or Tensor[B, N, >=3].
            sweep_ids: list[LongTensor[N_b]] or Tensor[B, N].
            origins: list[Tensor[S_b, 3]] or Tensor[B, S, 3].
            gt_boxes / gt_labels: optional per-sample boxes / labels.

        Returns:
            binary_gt: uint8 [B, nz, ny, nx] in {0=free, 1=occ, 255=unknown}.
            semantic_gt: int64 [B, nz, ny, nx] or None.
        """
        x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
        vxy = voxel_size_xy if voxel_size_xy is not None else voxel_size
        vz = voxel_size
        nx = round((x_max - x_min) / vxy)
        ny = round((y_max - y_min) / vxy)
        nz = round((z_max - z_min) / vz)

        if torch.is_tensor(lidar_pts):
            B = lidar_pts.shape[0]
            device = lidar_pts.device
            pts_list = [lidar_pts[b] for b in range(B)]
            sid_list = [sweep_ids[b] for b in range(B)]
            org_list = [origins[b] for b in range(B)]
        else:
            B = len(lidar_pts)
            device = (lidar_pts[0].device
                      if B > 0 and torch.is_tensor(lidar_pts[0])
                      else torch.device('cpu'))
            pts_list = list(lidar_pts)
            sid_list = list(sweep_ids)
            org_list = list(origins)

        binary_out = np.full((B, nz, ny, nx), OCC_UNKNOWN, dtype=np.uint8)
        semantic_out = (np.zeros((B, nz, ny, nx), dtype=np.int64)
                        if gt_boxes is not None else None)

        for b in range(B):
            pts_b, sid_b, org_b = pts_list[b], sid_list[b], org_list[b]
            if torch.is_tensor(pts_b):
                pts_np = pts_b.detach().cpu().numpy().astype(np.float32)
            else:
                pts_np = np.asarray(pts_b, dtype=np.float32)
            if torch.is_tensor(sid_b):
                sid_np = sid_b.detach().cpu().numpy().astype(np.int64)
            else:
                sid_np = np.asarray(sid_b, dtype=np.int64)
            if torch.is_tensor(org_b):
                org_np = org_b.detach().cpu().numpy().astype(np.float32)
            else:
                org_np = np.asarray(org_b, dtype=np.float32)

            if pts_np.shape[0] == 0 or org_np.shape[0] == 0:
                continue

            # Drop padded points (col0 == -999 sentinel).
            valid = pts_np[:, 0] > -900.0
            pts_np = pts_np[valid]
            sid_np = sid_np[valid]
            if pts_np.shape[0] == 0:
                continue

            grid = np.full((nz, ny, nx), -1, dtype=np.int8)
            _raytrace_voxels(org_np, pts_np[:, :3].copy(), sid_np,
                             float(x_min), float(y_min), float(z_min),
                             float(vxy), float(vz), int(nx), int(ny), int(nz),
                             grid)

            # int8 grid -> uint8 with UNKNOWN = 255.
            binary_b = binary_out[b]
            binary_b[grid == 1] = OCC_OCCUPIED
            binary_b[grid == 0] = OCC_FREE

            if (semantic_out is None or gt_boxes is None
                    or gt_labels is None):
                continue

            boxes = (gt_boxes[b].cpu().numpy()
                     if torch.is_tensor(gt_boxes[b]) else gt_boxes[b])
            labels = (gt_labels[b].cpu().numpy()
                      if torch.is_tensor(gt_labels[b]) else gt_labels[b])

            if boxes.shape[0] == 0:
                bg = (binary_b == OCC_OCCUPIED) & (semantic_out[b] == 0)
                semantic_out[b][bg] = OCC_GENERIC_OCCUPIED
                continue

            cx, cy, cz = boxes[:, 0], boxes[:, 1], boxes[:, 2]
            bl, bw, bh = boxes[:, 3], boxes[:, 4], boxes[:, 5]
            yaws = boxes[:, 6]

            for n in range(boxes.shape[0]):
                lbl = int(labels[n]) + 1
                yaw = float(yaws[n])
                _cx, _cy, _cz = cx[n], cy[n], cz[n]
                _bl, _bw, _bh = bl[n], bw[n], bh[n]

                # Voxel range covered by the rotated box.
                hl, hw = _bl / 2, _bw / 2
                cos_y, sin_y = np.cos(yaw), np.sin(yaw)
                cxs, cys = [], []
                for dx, dy in [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]:
                    cxs.append(_cx + dx * cos_y - dy * sin_y)
                    cys.append(_cy + dx * sin_y + dy * cos_y)
                xi0 = max(0, int((min(cxs) - x_min) / vxy))
                xi1 = min(nx, int((max(cxs) - x_min) / vxy) + 1)
                yi0 = max(0, int((min(cys) - y_min) / vxy))
                yi1 = min(ny, int((max(cys) - y_min) / vxy) + 1)
                zi0 = max(0, int((_cz - _bh / 2 - z_min) / vz))
                zi1 = min(nz, int((_cz + _bh / 2 - z_min) / vz) + 1)
                if xi0 >= xi1 or yi0 >= yi1 or zi0 >= zi1:
                    continue

                gz, gy, gx = np.meshgrid(np.arange(zi0, zi1),
                                         np.arange(yi0, yi1),
                                         np.arange(xi0, xi1),
                                         indexing='ij')
                vc = np.stack([
                    gx.ravel() * vxy + x_min + vxy / 2,
                    gy.ravel() * vxy + y_min + vxy / 2,
                    gz.ravel() * vz + z_min + vz / 2,
                ], axis=1)
                in_rb = CenterPoint._pts_in_rotated_box(
                    vc, _cx, _cy, _cz, _bl, _bw, _bh,
                    yaw).reshape(zi1 - zi0, yi1 - yi0, xi1 - xi0)

                region_bin = binary_b[zi0:zi1, yi0:yi1, xi0:xi1]
                surface = (region_bin == OCC_OCCUPIED) & in_rb
                semantic_out[b, zi0:zi1, yi0:yi1, xi0:xi1][surface] = lbl

            bg = (binary_b == OCC_OCCUPIED) & (semantic_out[b] == 0)
            semantic_out[b][bg] = OCC_GENERIC_OCCUPIED

        binary_gt = torch.from_numpy(binary_out).to(device)
        semantic_gt = (torch.from_numpy(semantic_out).to(device)
                       if semantic_out is not None else None)
        return binary_gt, semantic_gt

    @staticmethod
    def get_occ_loss(occ_preds, binary_gt, semantic_gt=None,
                     binary_weight=1.0, semantic_weight=1.0, dice_weight=1.0,
                     focal_gamma=2.0, class_weights=None, num_classes=12):
        """Stage I decoder loss (Eq. 1 of the paper):
        binary focal + binary Dice + semantic focal + semantic Dice, computed
        on observed (non-UNKNOWN) voxels only.

        Args:
            occ_preds: [B, K, Z, H, W] logits (class 0 = free).
            binary_gt: [B, Z, H, W] in {0=free, 1=occ, 255=unknown}.
            semantic_gt: [B, Z, H, W] class ids.
        """
        losses = {}
        if class_weights is not None:
            class_weights = class_weights.to(occ_preds.device)

        # UNKNOWN voxels are dropped from every term: 0 + explicit valid mask
        # for the binary path, ignore_index (-1) for the semantic path.
        unknown_mask = (binary_gt == OCC_UNKNOWN)
        has_unknown = (bool(unknown_mask.any().item())
                       if unknown_mask.numel() > 0 else False)
        if has_unknown:
            binary_gt = binary_gt.clone()
            binary_gt[unknown_mask] = 0
            if semantic_gt is not None:
                semantic_gt = semantic_gt.clone()
                semantic_gt[unknown_mask] = -1
        valid_mask = (~unknown_mask) if has_unknown else None

        # A. Binary (free vs. occupied): collapse the K-way logits into two
        # logits, free = class 0 and occupied = logsumexp over classes 1..K-1.
        free_logit = occ_preds[:, 0:1]
        occupied_logit = torch.logsumexp(occ_preds[:, 1:], dim=1, keepdim=True)
        binary_logits = torch.cat([free_logit, occupied_logit], dim=1)

        B2 = binary_logits.shape[0]
        binary_logits_flat = binary_logits.reshape(B2, 2, -1)  # [B, 2, L]
        binary_target = binary_gt.reshape(B2, -1).long()  # [B, L]
        if valid_mask is not None:
            binary_target = binary_target.masked_fill(
                ~valid_mask.reshape(B2, -1), -1)

        occ_count = (binary_target == 1).sum()
        if occ_count == 0:
            binary_loss = occ_preds.sum() * 0.0
        else:
            binary_loss = semantic_focal_loss(binary_logits_flat,
                                              binary_target,
                                              gamma=focal_gamma,
                                              ignore_index=-1)
            occupied_prob = torch.softmax(binary_logits, dim=1)[:, 1]
            op_flat = occupied_prob.reshape(-1)
            bg_flat = binary_gt.reshape(-1).float()
            if valid_mask is not None:
                vm_flat = valid_mask.reshape(-1)
                op_flat = op_flat[vm_flat]
                bg_flat = bg_flat[vm_flat]
            losses['binary_dice_loss'] = dice_weight * dice_loss_from_prob(
                op_flat, bg_flat)
        losses['binary_loss'] = binary_weight * binary_loss

        # B. Semantic (K-way).
        if semantic_gt is not None:
            B, C = occ_preds.shape[:2]
            logits = occ_preds.reshape(B, C, -1)
            target = semantic_gt.reshape(B, -1)
            losses['semantic_loss'] = semantic_weight * semantic_focal_loss(
                logits, target, weights=class_weights, gamma=focal_gamma,
                ignore_index=-1)
            losses['semantic_dice_loss'] = dice_weight * semantic_dice_loss(
                logits, target, num_classes=num_classes, ignore_index=-1)

        losses['total'] = sum(losses.values())
        return losses
