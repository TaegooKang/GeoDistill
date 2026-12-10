"""Shared components of the GeoDistill Stage I / Stage II experiments:
CenterPoint teacher config, ray-trace datasets, the geometry decoder loader
and the distillation losses.
"""
import torch
import torch.nn.functional as F
from mmdet.core import reduce_mean

from geodistill.datasets.nusc_det_dataset_lidar import NuscDetDataset, collate_fn
from geodistill.layers.heads.occ_head import OccHead_mlp
from geodistill.models.centerpoint import CenterPoint

# Occupancy grid (key-frame ego coordinates): 128 x 128 x 10 voxels of 0.8 m.
OCC_PC_RANGE = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
OCC_VOXEL_SIZE_XY = 0.8
OCC_VOXEL_SIZE_Z = 0.8
OCC_NZ = 10
# 0 = free, 1..10 = nuScenes detection classes, 11 = generic occupied.
OCC_NUM_CLASSES = 12

DEFAULT_LIDAR_CKPT_PATH = 'pretrained/centerpoint.pth'
DEFAULT_DECODER_CKPT_PATH = 'pretrained/geometry_decoder.pth'


# ----------------------------------------------------------------------------
# LiDAR teacher
# ----------------------------------------------------------------------------

def build_centerpoint_lidar_conf():
    """CenterPoint (voxel 0.1 m, 10 sweeps) teacher config."""
    point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    voxel_size = [0.1, 0.1, 0.2]

    bbox_coder = dict(
        type='CenterPointBBoxCoder',
        post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
        max_num=500,
        score_threshold=0.1,
        out_size_factor=8,
        voxel_size=voxel_size[:2],
        pc_range=[-51.2, -51.2, -5, 51.2, 51.2, 3],
        code_size=9)

    train_cfg = dict(
        pts=dict(
            grid_size=[1024, 1024, 40],
            voxel_size=voxel_size,
            out_size_factor=8,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]))
    test_cfg = dict(
        pts=dict(
            post_center_limit_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 12, 10, 1, 0.85, 0.175],
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            nms_type='circle',
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2))

    return dict(
        type='CenterPoint',
        pts_voxel_layer=dict(
            point_cloud_range=point_cloud_range,
            max_num_points=10,
            voxel_size=voxel_size,
            max_voxels=(90000, 120000)),
        pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=5),
        pts_middle_encoder=dict(
            type='SparseEncoder',
            in_channels=5,
            sparse_shape=[41, 1024, 1024],
            output_channels=128,
            order=('conv', 'norm', 'act'),
            encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128),
                              (128, 128)),
            encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]),
                              (0, 0)),
            block_type='basicblock'),
        pts_backbone=dict(
            type='SECOND',
            in_channels=256,
            out_channels=[128, 256],
            layer_nums=[5, 5],
            layer_strides=[1, 2],
            norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
            conv_cfg=dict(type='Conv2d', bias=False)),
        pts_neck=dict(
            type='SECONDFPN',
            in_channels=[128, 256],
            out_channels=[256, 256],
            upsample_strides=[1, 2],
            norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
            upsample_cfg=dict(type='deconv', bias=False),
            use_conv_for_no_stride=True),
        pts_bbox_head=dict(
            type='CenterHead',
            in_channels=sum([256, 256]),
            tasks=[
                dict(num_class=1, class_names=['car']),
                dict(num_class=2, class_names=['truck',
                                               'construction_vehicle']),
                dict(num_class=2, class_names=['bus', 'trailer']),
                dict(num_class=1, class_names=['barrier']),
                dict(num_class=2, class_names=['motorcycle', 'bicycle']),
                dict(num_class=2, class_names=['pedestrian',
                                               'traffic_cone']),
            ],
            common_heads=dict(reg=(2, 2),
                              height=(1, 2),
                              dim=(3, 2),
                              rot=(2, 2),
                              vel=(2, 2)),
            share_conv_channel=64,
            bbox_coder=bbox_coder,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            separate_head=dict(type='SeparateHead',
                               init_bias=-2.19,
                               final_kernel=3),
            loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
            loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=0.25),
            norm_bbox=True),
    )


# ----------------------------------------------------------------------------
# Datasets with ray-trace inputs
# ----------------------------------------------------------------------------

class NuscDetRaytraceDataset(NuscDetDataset):
    """Stage I: train sample + per-sample ray-traced semantic occupancy GT.

    Points, sensor origins and GT boxes are all expressed in the
    BDA-augmented key-ego frame before ray tracing.
    """

    def __init__(self,
                 occ_pc_range=OCC_PC_RANGE,
                 occ_voxel_size_z=OCC_VOXEL_SIZE_Z,
                 occ_voxel_size_xy=OCC_VOXEL_SIZE_XY,
                 **kwargs):
        super().__init__(**kwargs)
        self.occ_pc_range = occ_pc_range
        self.occ_voxel_size_z = occ_voxel_size_z
        self.occ_voxel_size_xy = occ_voxel_size_xy

    def __getitem__(self, idx):
        # Parent layout (return_lidar=True, return_depth=False):
        #   5: bda_mat, 7: img_metas, 8: gt_boxes, 9: gt_labels, 10: lidar pts
        ret_list = super().__getitem__(idx)
        bda_rot = ret_list[5][:3, :3]
        gt_boxes = ret_list[8]
        gt_labels = ret_list[9]

        real_idx = self.sample_indices[idx] if self.use_cbgs else idx
        info = self.infos[real_idx]
        lidar_infos = [[info['lidar_infos']] + info['lidar_sweeps']]
        lidar_idx = self.sample_lidar_augmentation()
        points, sweep_ids, origins = self.get_lidar_points_with_origins(
            lidar_infos, bda_rot, lidar_idx)

        binary_gt, semantic_gt = CenterPoint.get_occ_gt_raytrace(
            [points], [sweep_ids], [origins],
            point_cloud_range=self.occ_pc_range,
            voxel_size=self.occ_voxel_size_z,
            voxel_size_xy=self.occ_voxel_size_xy,
            gt_boxes=[gt_boxes],
            gt_labels=[gt_labels])
        ret_list.append(binary_gt[0])  # uint8 [nz, ny, nx] (0/1/255)
        ret_list.append(semantic_gt[0])  # int64 [nz, ny, nx]
        return ret_list


def collate_fn_raytrace(data, is_return_depth=False, is_return_lidar=True):
    """Stage I collate: stack the two trailing occupancy GT tensors."""
    binary_batch = [item[-2] for item in data]
    semantic_batch = [item[-1] for item in data]
    ret = collate_fn([item[:-2] for item in data],
                     is_return_depth=is_return_depth,
                     is_return_lidar=is_return_lidar)
    ret.append(torch.stack(binary_batch))
    ret.append(torch.stack(semantic_batch))
    return ret


class NuscDetDatasetOnlineRaytrace(NuscDetDataset):
    """Stage II: train sample + raw ray-trace inputs (points, sweep ids,
    sensor origins). The free / occupied / unknown mask is built on the fly
    in the training step."""

    def __getitem__(self, idx):
        real_idx = self.sample_indices[idx] if self.use_cbgs else idx
        ret = super().__getitem__(idx)
        bda_rot = ret[5][:3, :3]

        info = self.infos[real_idx]
        lidar_infos = [[info['lidar_infos']] + info['lidar_sweeps']]
        lidar_idx = self.sample_lidar_augmentation()
        points, sweep_ids, origins = self.get_lidar_points_with_origins(
            lidar_infos, bda_rot, lidar_idx)
        ret.append(points)
        ret.append(sweep_ids)
        ret.append(origins)
        return ret


def collate_fn_online_raytrace(data, is_return_depth=True,
                               is_return_lidar=True):
    """Keep ray-trace tensors as lists (each sample has a different N)."""
    points_list = [item[-3] for item in data]
    sweep_ids_list = [item[-2] for item in data]
    origins_list = [item[-1] for item in data]
    ret = collate_fn([item[:-3] for item in data],
                     is_return_depth=is_return_depth,
                     is_return_lidar=is_return_lidar)
    ret.append(points_list)
    ret.append(sweep_ids_list)
    ret.append(origins_list)
    return ret


# ----------------------------------------------------------------------------
# Geometry decoder
# ----------------------------------------------------------------------------

def build_geometry_decoder():
    return OccHead_mlp(in_channels=512,
                       mid_channels=256,
                       nz=OCC_NZ,
                       num_classes=OCC_NUM_CLASSES,
                       upsample_factor=1)


def load_geometry_decoder(ckpt_path):
    """Build the decoder and load the Stage I weights (``model.occ_head.*``
    keys of a Stage I checkpoint). The returned decoder is frozen."""
    if ckpt_path is None:
        raise ValueError('--occ-ckpt-path (Stage I geometry decoder) is '
                         'required')
    decoder = build_geometry_decoder()
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = {
        k.replace('model.occ_head.', ''): v
        for k, v in ckpt['state_dict'].items()
        if k.startswith('model.occ_head.')
    }
    decoder.load_state_dict(state)
    for param in decoder.parameters():
        param.requires_grad = False
    return decoder


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------

def unwrap_model(model):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def get_online_occ_valid_mask(ray_points, ray_sweep_ids, ray_origins,
                              point_cloud_range=OCC_PC_RANGE,
                              voxel_size_xy=OCC_VOXEL_SIZE_XY,
                              voxel_size_z=OCC_VOXEL_SIZE_Z):
    """Ray-traced free / occupied mask; returns (binary_gt, observed_mask)."""
    binary_gt, _ = CenterPoint.get_occ_gt_raytrace(
        ray_points, ray_sweep_ids, ray_origins,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size_z,
        voxel_size_xy=voxel_size_xy)
    return binary_gt, binary_gt != 255


def get_feature_distill_loss(lidar_feat, distill_feats, bev_mask=None,
                             channel_chunk=None):
    """MSE between teacher and student BEV features, weighted by the GT
    heatmap (``bev_mask``) when given."""
    label_losses = 0.0
    masks = None

    if bev_mask is not None:
        bev_mask = torch.cat(bev_mask, dim=1).sum(1).unsqueeze(1)
        _, _, width, height = bev_mask.shape
        masks = [
            bev_mask,
            F.interpolate(bev_mask.float(),
                          size=(width // 2, height // 2),
                          mode='bilinear',
                          align_corners=True),
        ]

    for i, student_feat in enumerate(distill_feats):
        teacher_feat = lidar_feat[i].detach()
        if teacher_feat.shape[2:] != student_feat.shape[2:]:
            teacher_feat = F.interpolate(teacher_feat,
                                         size=student_feat.shape[2:],
                                         mode='bilinear',
                                         align_corners=False)

        batch_size, channels, height, width = student_feat.shape
        if channel_chunk is None:
            loss_map = F.mse_loss(student_feat, teacher_feat,
                                  reduction='none').sum(1)
        else:
            # Chunk over channels to bound the fp32 temporary.
            loss_map = student_feat.new_zeros((batch_size, height, width),
                                              dtype=torch.float32)
            channel_chunk = min(max(1, int(channel_chunk)), channels)
            for start in range(0, channels, channel_chunk):
                end = min(start + channel_chunk, channels)
                diff = (student_feat[:, start:end].float() -
                        teacher_feat[:, start:end].float())
                loss_map = loss_map + diff.square().sum(1)

        if masks is not None:
            mask = masks[min(i, len(masks) - 1)].to(device=loss_map.device,
                                                    dtype=torch.float32)
            if mask.shape[-2:] != loss_map.shape[-2:]:
                mask = F.interpolate(mask,
                                     size=loss_map.shape[-2:],
                                     mode='bilinear',
                                     align_corners=True)
            mask = mask.squeeze(1)
            label_loss = (loss_map * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            denom = loss_map.new_tensor(float(batch_size * height * width))
            label_loss = loss_map.sum() / denom
        label_losses = label_losses + label_loss

    return label_losses


def _anno_box(task_pred):
    fields = [
        task_pred['reg'], task_pred['height'], task_pred['dim'],
        task_pred['rot']
    ]
    if 'vel' in task_pred:
        fields.append(task_pred['vel'])
    return torch.cat(fields, dim=1)


def get_response_loss_without_heatmap(model, targets, preds_dicts,
                                      teacher_dicts):
    """Detection loss + response distillation on the box-regression maps at
    GT object locations (no teacher heatmap term)."""
    model = unwrap_model(model)
    detection_loss = model.loss(targets, preds_dicts)

    head = model.head
    _, anno_boxes, inds, masks = targets
    response_loss = 0
    for task_id, (preds_dict, teacher_dict) in enumerate(
            zip(preds_dicts, teacher_dicts)):
        student_task = preds_dict[0]
        teacher_task = teacher_dict[0]
        student_task['anno_box'] = _anno_box(student_task)
        teacher_task['anno_box'] = _anno_box(teacher_task).detach()

        target_box = anno_boxes[task_id]
        ind = inds[task_id]

        pred = student_task['anno_box'].permute(0, 2, 3, 1).contiguous()
        pred = pred.view(pred.size(0), -1, pred.size(3))
        pred = head._gather_feat(pred, ind)

        teacher = teacher_task['anno_box'].permute(0, 2, 3, 1).contiguous()
        teacher = teacher.view(teacher.size(0), -1, teacher.size(3))
        teacher = head._gather_feat(teacher, ind)

        mask = masks[task_id].unsqueeze(2).expand_as(target_box).float()
        num = masks[task_id].float()
        num = torch.clamp(reduce_mean(target_box.new_tensor(num.sum())),
                          min=1e-4).item()
        mask *= (~torch.isnan(target_box)).float()

        bbox_weights = mask * mask.new_tensor(head.train_cfg['code_weights'])
        response_loss = response_loss + head.loss_bbox(
            pred, teacher, bbox_weights, avg_factor=num)

    return detection_loss, response_loss


def resize_valid_mask(valid_mask, target_shape, device, dtype):
    if valid_mask is None:
        return None
    valid_mask = valid_mask.to(device=device, dtype=dtype)
    if valid_mask.shape[-3:] != target_shape:
        valid_mask = F.interpolate(valid_mask[:, None],
                                   size=target_shape,
                                   mode='nearest').squeeze(1)
    return valid_mask


def occ_kl_loss(student_occ, teacher_occ, temperature, valid_mask=None,
                z_chunk=None):
    """Voxel-wise KL(p_T || p_S) averaged over valid voxels (Eq. 3)."""
    target_shape = student_occ.shape[-3:]
    valid_mask = resize_valid_mask(
        valid_mask, target_shape, student_occ.device,
        torch.float32 if z_chunk is not None else student_occ.dtype)

    if z_chunk is None:
        teacher_prob = F.softmax(teacher_occ / temperature, dim=1).detach()
        student_log_prob = F.log_softmax(student_occ / temperature, dim=1)
        kl_per_voxel = F.kl_div(student_log_prob, teacher_prob,
                                reduction='none').sum(dim=1) * (
                                    temperature * temperature)
        if valid_mask is None:
            return kl_per_voxel.mean()
        denom = valid_mask.sum().clamp_min(1.0)
        return (kl_per_voxel * valid_mask).sum() / denom

    # Chunk over z to bound the fp32 temporaries.
    loss_sum = student_occ.new_zeros((), dtype=torch.float32)
    denom = student_occ.new_zeros((), dtype=torch.float32)
    num_z = student_occ.shape[2]
    z_chunk = max(1, int(z_chunk))
    for start in range(0, num_z, z_chunk):
        end = min(start + z_chunk, num_z)
        teacher_prob = F.softmax(teacher_occ[:, :, start:end].float() /
                                 temperature,
                                 dim=1).detach()
        student_log_prob = F.log_softmax(student_occ[:, :, start:end].float() /
                                         temperature,
                                         dim=1)
        kl_per_voxel = F.kl_div(student_log_prob, teacher_prob,
                                reduction='none').sum(dim=1) * (
                                    temperature * temperature)
        if valid_mask is None:
            loss_sum = loss_sum + kl_per_voxel.sum()
            denom = denom + kl_per_voxel.numel()
        else:
            mask = valid_mask[:, start:end]
            loss_sum = loss_sum + (kl_per_voxel * mask).sum()
            denom = denom + mask.sum()
    return loss_sum / denom.clamp_min(1.0)


def occ_soft_dice_loss(student_occ, teacher_occ, temperature,
                       valid_mask=None, eps=1e-6):
    """Class-wise soft Dice between p_T and p_S over valid voxels (Eq. 4)."""
    teacher_prob = F.softmax(teacher_occ / temperature, dim=1).detach()
    student_prob = F.softmax(student_occ / temperature, dim=1)

    if valid_mask is not None:
        valid_mask = valid_mask.to(device=student_prob.device,
                                   dtype=student_prob.dtype)
        if valid_mask.shape[-3:] != student_prob.shape[-3:]:
            valid_mask = F.interpolate(valid_mask[:, None],
                                       size=student_prob.shape[-3:],
                                       mode='nearest').squeeze(1)
        valid_mask = valid_mask[:, None]
        teacher_prob = teacher_prob * valid_mask
        student_prob = student_prob * valid_mask

    reduce_dims = (0, 2, 3, 4)
    intersection = (student_prob * teacher_prob).sum(dim=reduce_dims)
    denominator = (student_prob.sum(dim=reduce_dims) +
                   teacher_prob.sum(dim=reduce_dims))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()
