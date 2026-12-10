"""GeoDistill student model: BEVDepth camera detector + frozen CenterPoint
LiDAR teacher.

During training the forward pass returns, besides the student detections,
everything the distillation losses need (teacher responses, teacher / student
BEV features). At inference only the camera branch runs.
"""
import torch
import torch.nn.functional as F
from mmdet3d.models import build_detector
from torch import nn

from geodistill.layers.backbones.adaptor import DistillAdaptor
from geodistill.layers.backbones.base_lss_fpn import BaseLSSFPN
from geodistill.layers.heads.kd_head import KDHead

__all__ = ['GeoDistill']


class GeoDistill(nn.Module):
    """BEVDepth student with a frozen CenterPoint teacher.

    Args:
        backbone_conf (dict): Config of the camera BEV backbone (LSS).
        head_conf (dict): Config of the BEV detection head.
        labelenc_conf: Unused, kept for checkpoint / API compatibility.
        lidar_conf (dict): mmdet3d config of the CenterPoint teacher.
        le_ckpt_path: Unused, kept for checkpoint / API compatibility.
        lidar_ckpt_path (str): Path of the pretrained CenterPoint weights.
        is_train_depth (bool): Whether to return depth predictions in training.
    """

    def __init__(self,
                 backbone_conf,
                 head_conf,
                 labelenc_conf=None,
                 lidar_conf=None,
                 le_ckpt_path=None,
                 lidar_ckpt_path=None,
                 is_train_depth=False):
        super(GeoDistill, self).__init__()
        self.backbone = BaseLSSFPN(**backbone_conf)
        self.head = KDHead(**head_conf)
        self.is_train_depth = is_train_depth

        # Not used when ``use_fpn_lidar_distill`` is True (the released setting)
        # but kept so that released checkpoints load with strict=True.
        distill_in_feature = head_conf['bev_neck_conf']['in_channels'][:2]
        self.distill_encoder_lidar = DistillAdaptor(
            [x // 3 for x in distill_in_feature],
            out_features=[128, 256],
            stride=[1, 1])

        # Frozen LiDAR teacher.
        self.centerpoint = build_detector(lidar_conf)
        lidar_params = torch.load(lidar_ckpt_path, map_location='cpu')
        self.centerpoint.load_state_dict(lidar_params['state_dict'])
        for param in self.centerpoint.parameters():
            param.requires_grad = False
        self.centerpoint.eval()

        # The fused multi-frame BEV feature is bev_frame_channels * num_frames
        # wide and the current frame is its first bev_frame_channels channels.
        # A 1x1 conv (adaptor A in the paper) maps the current-frame slice to
        # the 512 channels the frozen geometry decoder expects.
        self.bev_frame_channels = backbone_conf['output_channels']
        self.occ_adaptor = nn.Conv2d(
            self.bev_frame_channels, 512, kernel_size=1, bias=True)

        # Feature distillation on the BEV-neck (FPN) output; the experiment
        # sets ``use_fpn_lidar_distill`` and ``fpn_lidar_adaptor``.
        self.use_fpn_lidar_distill = False
        self.fpn_lidar_adaptor = None
        self.compute_lidar_preds = True

    def train(self, mode=True):
        """Keep the frozen LiDAR teacher in inference mode."""
        super().train(mode)
        self.centerpoint.eval()
        return self

    @torch.no_grad()
    def _teacher_forward(self, lidar_pts):
        # The sparse-conv LiDAR teacher is an FP32 inference model: keep AMP off.
        with torch.cuda.amp.autocast(enabled=False):
            voxels, num_points, coors = self.centerpoint.voxelize(
                lidar_pts.squeeze(1).float())
            voxel_features = self.centerpoint.pts_voxel_encoder(
                voxels, num_points, coors)
            batch_size = coors[-1, 0] + 1
            lidar_feats = self.centerpoint.pts_middle_encoder(
                voxel_features, coors, batch_size)
            lidar_feats = self.centerpoint.pts_backbone(lidar_feats)
            lidar_feats_out = lidar_feats

            lidar_feats = self.centerpoint.pts_neck(lidar_feats)
            if isinstance(lidar_feats, (list, tuple)):
                teacher_bev_feat = torch.cat(lidar_feats, dim=1)  # [B,512,H,W]
            else:
                teacher_bev_feat = lidar_feats
            lidar_preds = (self.centerpoint.pts_bbox_head(lidar_feats)
                           if self.compute_lidar_preds else None)
        return teacher_bev_feat, lidar_preds, lidar_feats_out

    def forward(self,
                bev_mask=None,
                bev_box=None,
                bev_label=None,
                x=None,
                mats_dict=None,
                lidar_pts=None,
                timestamps=None):
        """Forward function.

        Args:
            x (Tensor): Multi-view sweep images.
            mats_dict (dict): Camera / augmentation matrices (see BEVDepth).
            lidar_pts (Tensor): LiDAR points fed to the teacher (training only).
            timestamps (long): Timestamp. Default: None.

        Returns:
            Training: ``(preds, lidar_preds, depth_pred, distill_feats_lidar,
            lidar_feats, None, None, extras)``. Inference: ``preds``.
        """
        if not (self.is_train_depth and self.training):
            x = self.backbone(x, mats_dict, timestamps)
            preds, _, _ = self.head(x)
            return preds

        x, depth_pred = self.backbone(x,
                                      mats_dict,
                                      timestamps,
                                      is_return_depth=True)
        teacher_bev_feat, lidar_preds, lidar_feats_out = self._teacher_forward(
            lidar_pts)

        # backbone_out: BEV-backbone stages; fpn_output: BEV-neck output that
        # feeds the CenterHead.
        preds, backbone_out, fpn_output = self.head(x)

        if self.use_fpn_lidar_distill:
            student_lidar_feat = fpn_output
            if self.fpn_lidar_adaptor is not None:
                student_lidar_feat = self.fpn_lidar_adaptor(student_lidar_feat)
            if student_lidar_feat.shape[2:] != teacher_bev_feat.shape[2:]:
                student_lidar_feat = F.interpolate(
                    student_lidar_feat,
                    size=teacher_bev_feat.shape[2:],
                    mode='bilinear',
                    align_corners=False)
            if student_lidar_feat.shape[1] != teacher_bev_feat.shape[1]:
                raise RuntimeError(
                    'FPN lidar distill channel mismatch: '
                    f'student={tuple(student_lidar_feat.shape)}, '
                    f'teacher={tuple(teacher_bev_feat.shape)}')
            distill_feats_lidar = [student_lidar_feat]
            lidar_feats_out = [teacher_bev_feat]
        else:
            c1 = backbone_out[0].shape[1] // 3
            c2 = backbone_out[1].shape[1] // 3
            distill_feats_lidar = self.distill_encoder_lidar(
                [backbone_out[0][:, c1:c1 * 2], backbone_out[1][:, c2:c2 * 2]])

        # Student geometry is read from the current-frame slice of the BEV
        # feature that enters the detection backbone.
        current_frame_feat = backbone_out[0][:, :self.bev_frame_channels]
        student_bev_feat = self.occ_adaptor(current_frame_feat)

        extras = {
            'student_bev': student_bev_feat,
            'teacher_bev': teacher_bev_feat,
        }
        return (preds, lidar_preds, depth_pred, distill_feats_lidar,
                lidar_feats_out, None, None, extras)

    def get_targets(self, gt_boxes, gt_labels):
        return self.head.get_targets(gt_boxes, gt_labels)

    def loss(self, targets, preds_dicts):
        return self.head.loss(targets, preds_dicts)

    def response_loss(self, targets, preds_dicts, teacher_dicts):
        return self.head.response_loss(targets, preds_dicts, teacher_dicts)

    def get_bboxes(self, preds_dicts, img_metas=None, img=None, rescale=False):
        return self.head.get_bboxes(preds_dicts, img_metas, img, rescale)
