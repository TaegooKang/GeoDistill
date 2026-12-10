"""GeoDistill Stage II: distill LiDAR scene geometry into a BEVDepth student.

Setting of the paper's main results (Tables 1 and 2, ResNet-50):
  * student: BEVDepth, ResNet-50, 256x704, 5 frames (key_idxes [-2,-4,-6,-8]),
    192 BEV channels per frame
  * teacher: frozen CenterPoint fed points in its LIDAR_TOP frame; every
    teacher signal is warped back to the key-frame ego frame
  * losses: detection + depth
            + BEV feature distillation (FPN output, x0.3)
            + box-regression response distillation (no heatmap term)
            + geometry distillation through the frozen Stage I decoder
              (KL x50 + class-wise soft Dice x10, observed voxels only)
  * AdamW, fixed lr 4e-4 (image backbone x0.5), weight decay 1e-2,
    CBGS, 8 epochs, EMA, 4 GPUs x 4 samples

Train:
    python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r50_cbgs_e8.py \
        --amp_backend native -b 4 --gpus 4 --seed 777
Evaluate (EMA checkpoint written at the end of every epoch):
    python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r50_cbgs_e8.py \
        -e --ckpt_path outputs/geodistill_bevdepth_r50_cbgs_e8/7.pth -b 4 --gpus 4
"""
import copy
from functools import partial

import torch
import torch.nn as nn
from mmcv.runner import build_optimizer
from pytorch_lightning.callbacks import ModelCheckpoint

from geodistill.exps.base_cli import run_cli
from geodistill.exps.nuscenes.base_exp import \
    GeoDistillModel as BaseGeoDistillModel
from geodistill.exps.nuscenes.geodistill.common import (
    DEFAULT_DECODER_CKPT_PATH, DEFAULT_LIDAR_CKPT_PATH, OCC_PC_RANGE,
    OCC_VOXEL_SIZE_XY, OCC_VOXEL_SIZE_Z, NuscDetDatasetOnlineRaytrace,
    build_centerpoint_lidar_conf, collate_fn_online_raytrace,
    get_feature_distill_loss, get_online_occ_valid_mask,
    get_response_loss_without_heatmap, load_geometry_decoder, occ_kl_loss,
    occ_soft_dice_loss, unwrap_model)
from geodistill.exps.nuscenes.geodistill.frame_transform import (
    build_lidar2ego, ego_points_to_lidar, warp_bev_lidar_to_ego,
    warp_response_lidar_to_ego)
from geodistill.models.geodistill import GeoDistill

EXP_NAME = 'geodistill_bevdepth_r50_cbgs_e8'
MAX_EPOCHS = 8
KEY_IDXES = [-2, -4, -6, -8]
BEV_FRAME_CHANNELS = 192

FEAT_DISTILL_WEIGHT = 0.3
OCC_KL_WEIGHT = 50.0
OCC_DICE_WEIGHT = 10.0
TEMPERATURE = 1.0


class GeoDistillModel(BaseGeoDistillModel):

    def __init__(self,
                 occ_ckpt_path=DEFAULT_DECODER_CKPT_PATH,
                 lidar_ckpt_path=DEFAULT_LIDAR_CKPT_PATH,
                 occ_loss_z_chunk=1,
                 feature_loss_channel_chunk=128,
                 key_idxes=KEY_IDXES,
                 bev_frame_channels=BEV_FRAME_CHANNELS,
                 **kwargs):
        super().__init__(**kwargs)
        self.key_idxes = list(key_idxes)
        self.bev_frame_channels = int(bev_frame_channels)

        # The fused BEV feature is bev_frame_channels * num_frames wide.
        num_frames = len(self.key_idxes) + 1
        c = self.bev_frame_channels
        self.backbone_conf = copy.deepcopy(self.backbone_conf)
        self.head_conf = copy.deepcopy(self.head_conf)
        self.backbone_conf['output_channels'] = c
        self.head_conf['bev_backbone_conf']['in_channels'] = c * num_frames
        self.head_conf['bev_backbone_conf']['base_channels'] = c * 2
        self.head_conf['bev_neck_conf']['in_channels'] = [
            c * num_frames, c * 2, c * 4, c * 8
        ]
        self.head_conf['train_cfg']['code_weights'] = [1.0] * 10

        self.data_return_lidar = True
        self.data_use_cbgs = True
        self.optimizer_config = dict(
            type='AdamW',
            lr=4e-4,
            paramwise_cfg=dict(
                custom_keys={'backbone': dict(lr_mult=0.5)}),
            weight_decay=1e-2)

        self.lidar_conf = build_centerpoint_lidar_conf()
        self.model = GeoDistill(self.backbone_conf,
                                self.head_conf,
                                None,
                                self.lidar_conf,
                                None,
                                lidar_ckpt_path,
                                is_train_depth=True)

        # Frozen Stage I geometry decoder, shared by teacher and student.
        self.T = TEMPERATURE
        self.teacher_occ_head = load_geometry_decoder(occ_ckpt_path)

        self.occ_pc_range = OCC_PC_RANGE
        self.occ_voxel_size_xy = OCC_VOXEL_SIZE_XY
        self.occ_voxel_size_z = OCC_VOXEL_SIZE_Z
        self.occ_loss_z_chunk = max(1, int(occ_loss_z_chunk))
        self.feature_loss_channel_chunk = max(1,
                                              int(feature_loss_channel_chunk))

        # BEV feature distillation on the BEV-neck output (256 -> 512 ch).
        self.model.use_fpn_lidar_distill = True
        self.model.fpn_lidar_adaptor = nn.Conv2d(256, 512, kernel_size=1)

    def train(self, mode=True):
        result = super().train(mode)
        self.teacher_occ_head.eval()
        return result

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch):
        (sweep_imgs, mats, _, img_metas, gt_boxes, gt_labels, lidar_pts,
         depth_labels, ray_points, ray_sweep_ids, ray_origins) = batch
        if torch.cuda.is_available():
            for key, value in mats.items():
                mats[key] = value.cuda()
            sweep_imgs = sweep_imgs.cuda()
            lidar_pts = lidar_pts.cuda()
            gt_boxes = [gt_box.cuda() for gt_box in gt_boxes]
            gt_labels = [gt_label.cuda() for gt_label in gt_labels]
            depth_labels = depth_labels.cuda()

        # Points arrive in the (BDA-augmented) key ego frame; the CenterPoint
        # teacher is fed them in its native LIDAR_TOP frame.
        R, t = build_lidar2ego(img_metas,
                               device=lidar_pts.device,
                               dtype=torch.float32)
        lidar_pts_teacher = ego_points_to_lidar(lidar_pts, R, t)

        model = unwrap_model(self.model)
        bev_mask, bev_box, bev_label, targets = model.get_targets(
            gt_boxes, gt_labels)
        (preds, lidar_preds, depth_preds, distill_feats_lidar, lidar_feats,
         _, _, extras) = self.model(bev_mask, bev_box, bev_label, sweep_imgs,
                                    mats, lidar_pts_teacher)
        student_bev = extras['student_bev']  # ego frame
        teacher_bev = extras['teacher_bev']  # LIDAR_TOP frame
        del extras

        # Teacher signals -> ego frame.
        lidar_preds_ego = warp_response_lidar_to_ego(lidar_preds, R, t,
                                                     OCC_PC_RANGE)
        teacher_bev_ego = warp_bev_lidar_to_ego(teacher_bev, R, t,
                                                OCC_PC_RANGE)
        with torch.no_grad():
            # Cells outside the warped teacher grid carry no information.
            warp_valid = warp_bev_lidar_to_ego(
                torch.ones_like(teacher_bev[:, :1]), R, t,
                OCC_PC_RANGE) > 0.999
            # Observed voxels (free or occupied) of the ray-traced grid.
            _, valid_mask = get_online_occ_valid_mask(
                ray_points, ray_sweep_ids, ray_origins,
                point_cloud_range=self.occ_pc_range,
                voxel_size_xy=self.occ_voxel_size_xy,
                voxel_size_z=self.occ_voxel_size_z)
            valid_mask = valid_mask & warp_valid
            teacher_occ_logits = self.teacher_occ_head(teacher_bev_ego)

        # Detection + response distillation.
        detection_loss, response_loss = get_response_loss_without_heatmap(
            self.model, targets, preds, lidar_preds_ego)

        # Depth.
        if len(depth_labels.shape) == 5:
            depth_labels = depth_labels[:, 0, ...]
        depth_loss = self.get_depth_loss(depth_labels, depth_preds)

        # BEV feature distillation (lidar_feats == [teacher_bev]).
        lidar_feats_ego = [
            teacher_bev_ego if f is teacher_bev else warp_bev_lidar_to_ego(
                f, R, t, OCC_PC_RANGE) for f in lidar_feats
        ]
        del teacher_bev, lidar_feats
        lidar_distill_loss = get_feature_distill_loss(
            lidar_feats_ego,
            distill_feats_lidar,
            targets[0],
            channel_chunk=self.feature_loss_channel_chunk) * FEAT_DISTILL_WEIGHT
        del lidar_feats_ego, distill_feats_lidar

        # Geometry distillation through the frozen, shared decoder.
        student_occ_logits = self.teacher_occ_head(student_bev)
        occ_kl = occ_kl_loss(student_occ_logits,
                             teacher_occ_logits,
                             self.T,
                             valid_mask=valid_mask,
                             z_chunk=self.occ_loss_z_chunk) * OCC_KL_WEIGHT
        occ_dice = occ_soft_dice_loss(student_occ_logits,
                                      teacher_occ_logits,
                                      self.T,
                                      valid_mask=valid_mask) * OCC_DICE_WEIGHT
        del student_occ_logits, teacher_occ_logits, student_bev

        self.log('detection_loss', detection_loss)
        self.log('depth_loss', depth_loss)
        self.log('response_distill_loss', response_loss)
        self.log('feature_distill_loss', lidar_distill_loss)
        self.log('occ_kl_loss', occ_kl)
        self.log('occ_dice_loss', occ_dice)

        total_loss = detection_loss + depth_loss
        total_loss = total_loss + lidar_distill_loss
        total_loss = total_loss + occ_kl + occ_dice
        total_loss = total_loss + response_loss
        return total_loss

    def train_dataloader(self):
        train_dataset = NuscDetDatasetOnlineRaytrace(
            ida_aug_conf=self.ida_aug_conf,
            bda_aug_conf=self.bda_aug_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_paths=self.train_info_paths,
            is_train=True,
            use_cbgs=self.data_use_cbgs,
            img_conf=self.img_conf,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_depth=True,
            return_lidar=True,
            use_fusion=self.use_fusion,
        )
        return torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.batch_size_per_device,
            num_workers=4,
            drop_last=True,
            shuffle=True,
            collate_fn=partial(collate_fn_online_raytrace,
                               is_return_depth=True,
                               is_return_lidar=True),
            sampler=None,
        )

    def configure_optimizers(self):
        # Constant learning rate (no scheduler).
        return build_optimizer(self.model, self.optimizer_config)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def eval_step(self, batch, batch_idx, prefix: str):
        (sweep_imgs, mats, _, img_metas, _, _) = batch
        if torch.cuda.is_available():
            for key, value in mats.items():
                mats[key] = value.cuda()
            sweep_imgs = sweep_imgs.cuda()
        # Inference uses the camera branch only.
        preds = self.model(x=sweep_imgs, mats_dict=mats)
        results = unwrap_model(self.model).get_bboxes(preds, img_metas)
        for i in range(len(results)):
            results[i][0] = results[i][0].detach().cpu().numpy()
            results[i][1] = results[i][1].detach().cpu().numpy()
            results[i][2] = results[i][2].detach().cpu().numpy()
            results[i].append(img_metas[i])
        return results

    def on_load_checkpoint(self, checkpoint):
        """Accept the EMA checkpoints written by ``EMACallback`` (student
        ``model.*`` keys only) and released checkpoints without the frozen
        teacher weights: frozen modules are taken from this instance, every
        other key must match exactly."""
        state_dict = checkpoint['state_dict']
        own = self.state_dict()
        frozen_prefixes = ('teacher_occ_head.', 'model.centerpoint.')
        missing = [k for k in own if k not in state_dict]
        unexpected = [k for k in state_dict if k not in own]
        bad_missing = [k for k in missing if not k.startswith(frozen_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(
                'Checkpoint does not match the GeoDistill student. '
                f'Missing: {bad_missing[:10]} Unexpected: {unexpected[:10]}')
        for k in missing:
            state_dict[k] = own[k]

    @staticmethod
    def add_model_specific_args(parent_parser):  # pragma: no-cover
        parser = parent_parser
        parser.add_argument('--exp-name', type=str, default=EXP_NAME)
        parser.add_argument('--occ-ckpt-path',
                            type=str,
                            default=DEFAULT_DECODER_CKPT_PATH,
                            help='Stage I geometry decoder checkpoint')
        parser.add_argument('--lidar-ckpt-path',
                            type=str,
                            default=DEFAULT_LIDAR_CKPT_PATH,
                            help='pretrained CenterPoint teacher')
        parser.add_argument('--occ-loss-z-chunk', type=int, default=1)
        parser.add_argument('--feature-loss-channel-chunk',
                            type=int,
                            default=128)
        return parser


if __name__ == '__main__':
    run_cli(
        GeoDistillModel,
        extra_trainer_config_args={'epochs': MAX_EPOCHS},
        use_ema=True,
        extra_callbacks=[
            ModelCheckpoint(every_n_epochs=1, save_top_k=-1, save_last=True),
        ],
    )
