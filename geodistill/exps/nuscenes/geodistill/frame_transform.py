"""LIDAR_TOP <-> ego frame transforms for GeoDistill teacher alignment.

The pretrained CenterPoint teacher must be fed points in the LIDAR_TOP sensor
frame (its training convention), but the student BEV / occ GT live in the key
ego (vehicle) frame. This module:

  1. converts ego-frame points to the LIDAR_TOP frame before the teacher
     (``ego_points_to_lidar``), and
  2. warps the teacher BEV feature / dense head maps back to the ego frame so
     distillation stays spatially aligned with the ego-frame student
     (``warp_bev_lidar_to_ego`` / ``warp_response_lidar_to_ego``).

Frame handling per distillation signal (all in the ego frame at the loss):
  - feature : warp the teacher BEV feature (student mimics it).
  - occ     : warp the teacher BEV feature, then apply the *shared* occ_head
              (the decoder is trained on ego-warped LIDAR features, so it reads
              ego-frame features for both teacher and student). -> warp_bev.
  - response: apply CenterPoint's own (frozen) detection head on native LIDAR
              features, then warp the output dense maps. -> warp_response.

All transforms are per-sample: R, t come from ``img_metas`` (lidar2ego).

Note on AMP: Lightning wraps the whole training_step in autocast (precision=16),
which would downcast the geometric matmuls to fp16 and corrupt ~100 m
coordinates / mismatch dtypes. Every geometric op below runs under
``autocast(enabled=False)`` in fp32 and casts back to the caller's dtype.

Convention
----------
lidar2ego (source=lidar, target=ego):  p_ego = R @ p_lidar + t
To fill a target(ego) cell at physical p_ego we sample the source(lidar) map at
p_lidar = R^T (p_ego - t).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from pyquaternion import Quaternion


def build_lidar2ego(img_metas, device, dtype=torch.float32):
    """Return per-sample lidar->ego rotation R [B,3,3] and translation t [B,3].

    p_ego = R @ p_lidar + t
    """
    rots, trans = [], []
    for meta in img_metas:
        R = Quaternion(meta['lidar2ego_rotation']).rotation_matrix
        rots.append(np.asarray(R, dtype=np.float32))
        trans.append(np.asarray(meta['lidar2ego_translation'], dtype=np.float32))
    R = torch.from_numpy(np.stack(rots)).to(device=device, dtype=dtype)
    t = torch.from_numpy(np.stack(trans)).to(device=device, dtype=dtype)
    return R, t


def ego_points_to_lidar(pts, R, t):
    """Transform ego-frame points to the LIDAR_TOP frame.

    p_lidar = R^T (p_ego - t), applied to xyz only; extra feature channels
    (intensity, dt, ...) are preserved. Padded points (col0 <= -900 sentinel)
    are left untouched so the teacher voxelizer still drops them by range.

    Args:
        pts: [B, N, C] or [B, 1, N, C] (C >= 3), C0..2 = xyz.
        R:   [B, 3, 3]  lidar->ego rotation.
        t:   [B, 3]     lidar->ego translation.
    Returns:
        same shape / dtype as ``pts``.
    """
    squeezed = False
    if pts.dim() == 4:  # [B, 1, N, C]
        assert pts.shape[1] == 1, f'unexpected sweep dim: {tuple(pts.shape)}'
        pts = pts.squeeze(1)
        squeezed = True

    out = pts.clone()
    xyz = pts[..., :3]                                   # [B, N, 3]
    valid = pts[..., 0] > -900.0                         # [B, N]

    with autocast(enabled=False):
        shifted = xyz.float() - t.float()[:, None, :]
        lidar_xyz = torch.einsum('bij,bnj->bni',
                                 R.float().transpose(1, 2), shifted)
    out[..., :3] = torch.where(valid[..., None], lidar_xyz.to(out.dtype), xyz)
    if squeezed:
        out = out.unsqueeze(1)
    return out


def _sample_grid_2d(R, t, hw, pc_range):
    """Grid for F.grid_sample mapping target(ego) BEV cells to normalized
    source(lidar) coords (xy only). p_src = R2^T (p_tgt - t2).
    Returns fp32 grid [B,H,W,2], last dim ordered (x, y)."""
    B = R.shape[0]
    device = R.device
    xmin, ymin, _, xmax, ymax, _ = pc_range
    xc, xh = (xmax + xmin) / 2.0, (xmax - xmin) / 2.0
    yc, yh = (ymax + ymin) / 2.0, (ymax - ymin) / 2.0
    H, W = hw
    with autocast(enabled=False):
        Rf, tf = R.float(), t.float()
        xs = xmin + (torch.arange(W, device=device, dtype=torch.float32) + 0.5) \
            * (xmax - xmin) / W
        ys = ymin + (torch.arange(H, device=device, dtype=torch.float32) + 0.5) \
            * (ymax - ymin) / H
        gy, gx = torch.meshgrid(ys, xs)                  # [H,W] (default 'ij')
        p_tgt = torch.stack([gx, gy], dim=-1).reshape(1, -1, 2).expand(B, -1, 2)
        p_src = torch.einsum('bij,bnj->bni', Rf[:, :2, :2].transpose(1, 2),
                             p_tgt - tf[:, :2][:, None, :])
        nx = (p_src[..., 0] - xc) / xh
        ny = (p_src[..., 1] - yc) / yh
        grid = torch.stack([nx, ny], dim=-1).reshape(B, H, W, 2)
    return grid


def warp_bev_lidar_to_ego(feat, R, t, pc_range, mode='bilinear'):
    """Warp a BEV feature [B,C,H,W] from LIDAR_TOP to ego frame (xy)."""
    grid = _sample_grid_2d(R, t, feat.shape[-2:], pc_range)
    with autocast(enabled=False):
        warped = F.grid_sample(feat.float(), grid, mode=mode,
                               padding_mode='zeros', align_corners=False)
    return warped.to(feat.dtype)


def warp_response_lidar_to_ego(preds, R, t, pc_range,
                               heatmap_mode='bilinear', reg_mode='bilinear'):
    """Warp CenterHead dense outputs from LIDAR_TOP to ego frame.

    ``preds`` is a list over tasks, each element ``[dict]`` with keys
    heatmap / reg / height / dim / rot / vel. Spatial warp + per-field value
    conversion so the teacher targets match the ego-frame student head.
    Each field is returned in its original dtype.

    Field conversion (lidar->ego), yaw phi = yaw(R):
        heatmap : spatial only (scalar per class)
        dim     : spatial only (size, frame-invariant)
        reg     : spatial + rotate (reg - 0.5) by R2, then add 0.5 back.
                  reg is a cell-fractional offset referenced to the floor cell
                  index (not a free vector): the interpolated field behaves as
                  (center - sample_pos) + 0.5, so the 0.5 bias must be removed
                  before rotating. Translation is absorbed by the shifted
                  sampling position itself.
        height  : spatial + z += t_z
        rot     : spatial + yaw += phi   (channels = sin, cos)
        vel     : spatial + rotate vel vector by R2
    """
    with autocast(enabled=False):
        Rf, tf = R.float(), t.float()
        R2 = Rf[:, :2, :2]                               # [B,2,2] lidar->ego xy
        phi = torch.atan2(R2[:, 1, 0], R2[:, 0, 0])       # [B]
        cphi, sphi = torch.cos(phi), torch.sin(phi)
        tz = tf[:, 2]                                     # [B]

    def _warp(x, mode):
        grid = _sample_grid_2d(R, t, x.shape[-2:], pc_range)
        with autocast(enabled=False):
            return F.grid_sample(x.float(), grid, mode=mode,
                                 padding_mode='zeros', align_corners=False)

    def _rot_vec(vec):  # vec [B,2,H,W] fp32 -> R2 @ vec (per batch)
        vx, vy = vec[:, 0], vec[:, 1]
        ex = R2[:, 0, 0][:, None, None] * vx + R2[:, 0, 1][:, None, None] * vy
        ey = R2[:, 1, 0][:, None, None] * vx + R2[:, 1, 1][:, None, None] * vy
        return torch.stack([ex, ey], dim=1)

    out = []
    for task in preds:
        d = task[0]
        nd = {}
        for k, v in d.items():
            with autocast(enabled=False):
                if k == 'heatmap':
                    r = _warp(v, heatmap_mode)
                elif k == 'vel':
                    r = _rot_vec(_warp(v, reg_mode))
                elif k == 'reg':
                    # cell-fractional offset: rotate only the (reg - 0.5)
                    # component (see docstring); translation is handled by
                    # the shifted sampling position.
                    r = _rot_vec(_warp(v, reg_mode) - 0.5) + 0.5
                elif k == 'height':
                    r = _warp(v, reg_mode) + tz[:, None, None, None]
                elif k == 'rot':                          # channels: sin, cos
                    w = _warp(v, reg_mode)
                    s, c = w[:, 0], w[:, 1]
                    ns = s * cphi[:, None, None] + c * sphi[:, None, None]
                    nc = c * cphi[:, None, None] - s * sphi[:, None, None]
                    r = torch.stack([ns, nc], dim=1)
                else:                                     # dim + anything else
                    r = _warp(v, reg_mode)
            nd[k] = r.to(v.dtype)
        out.append([nd])
    return out


# ---------------------------------------------------------------------------
# Self-test (CPU, no data): warp round-trip + response value conversion.
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    PC = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    q = Quaternion([0.7078, -0.0065, 0.0106, -0.7063])   # real LIDAR_TOP->ego
    R = torch.from_numpy(np.asarray(q.rotation_matrix, np.float32))[None]
    t = torch.tensor([[0.944, 0.0, 1.84]], dtype=torch.float32)

    def inv(R, t):
        Ri = R.transpose(1, 2)
        return Ri, -torch.einsum('bij,bj->bi', Ri, t)
    Ri, ti = inv(R, t)

    # 2D round-trip on smooth content (CNN-feature-like), interior only.
    yy, xx = torch.meshgrid(torch.linspace(0, 6, 128), torch.linspace(0, 6, 128))
    feat = torch.stack([torch.sin(xx + 0.3 * c) + torch.cos(0.7 * yy + c)
                        for c in range(4)])[None]
    ego = warp_bev_lidar_to_ego(feat, R, t, PC)
    back = warp_bev_lidar_to_ego(ego, Ri, ti, PC)
    m = torch.zeros(1, 1, 128, 128); m[..., 24:104, 24:104] = 1
    print('[bev] interior relerr =',
          (((feat - back).abs() * m).sum() / m.sum() / feat.std()).item())

    # point transform: ego->lidar->ego round-trip.
    pts = torch.randn(1, 1, 100, 5) * 20
    lid = ego_points_to_lidar(pts, R, t)
    rec = ego_points_to_lidar(lid, Ri, ti)
    print('[pts] roundtrip max err =', (pts - rec).abs().max().item())

    # response rot/height value conversion.
    preds = [[{
        'heatmap': torch.zeros(1, 1, 128, 128),
        'reg': torch.full((1, 2, 128, 128), 0.5),   # cell-center fixed point
        'height': torch.zeros(1, 1, 128, 128),
        'dim': torch.zeros(1, 3, 128, 128),
        'rot': torch.stack([torch.zeros(1, 128, 128),
                            torch.ones(1, 128, 128)], dim=1),   # yaw 0
        'vel': torch.zeros(1, 2, 128, 128),
    }]]
    w = warp_response_lidar_to_ego(preds, R, t, PC)
    yaw = torch.atan2(w[0][0]['rot'][:, 0], w[0][0]['rot'][:, 1]).mean()
    phi = torch.atan2(R[:, 1, 0], R[:, 0, 0]).item()
    print(f'[rot] ego yaw={yaw.item():.4f} vs phi={phi:.4f} | '
          f'height={w[0][0]["height"].mean().item():.3f} (exp {t[0,2].item():.3f})')
    # reg=0.5 (cell center) must stay 0.5 for any yaw (interior cells only).
    reg_m = w[0][0]['reg'][..., 24:104, 24:104].mean(dim=(0, 2, 3))
    print(f'[reg] cell-center invariance: {[round(v, 4) for v in reg_m.tolist()]} '
          f'(exp [0.5, 0.5])')
