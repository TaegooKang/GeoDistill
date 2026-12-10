"""GeoDistill Stage I: learn to decode scene geometry from the teacher.

The pretrained CenterPoint teacher stays frozen; only the geometry decoder
(Conv3x3 512->256, BN, ReLU, Conv1x1 256->12*10) is trained. LiDAR points are
fed to the teacher in its LIDAR_TOP frame, the teacher BEV feature is warped
to the key-frame ego coordinate system (the frame of the camera student) and
decoded into 12-class occupancy logits on a 128 x 128 x 10 grid of 0.8 m
voxels. The target is the ray-traced, visibility-aware semantic occupancy
built on the fly from LiDAR points and GT boxes; unobserved voxels are
ignored. Loss: binary focal + binary Dice + semantic focal + semantic Dice.

Released decoder: AdamW lr 1e-3, weight decay 1e-4, CBGS, 2 epochs, EMA,
4 GPUs x 16 samples. The decoder to use in Stage II is the EMA checkpoint
written after the last epoch (``outputs/<exp-name>/1.pth``).

    python geodistill/exps/nuscenes/geodistill/stage1_geometry_decoder.py \
        --amp_backend native -b 16 --gpus 4
"""
from functools import partial

import torch

from geodistill.exps.base_cli import run_cli
from geodistill.exps.nuscenes.base_exp import \
    GeoDistillModel as BaseGeoDistillModel
from geodistill.exps.nuscenes.geodistill.common import (
    DEFAULT_LIDAR_CKPT_PATH, OCC_NUM_CLASSES, OCC_NZ, OCC_PC_RANGE,
    OCC_VOXEL_SIZE_XY, OCC_VOXEL_SIZE_Z, NuscDetRaytraceDataset,
    build_centerpoint_lidar_conf, collate_fn_raytrace)
from geodistill.exps.nuscenes.geodistill.frame_transform import (
    build_lidar2ego, ego_points_to_lidar, warp_bev_lidar_to_ego)
from geodistill.models.centerpoint import CenterPoint

EXP_NAME = 'stage1_geometry_decoder_cbgs_e2'
MAX_EPOCHS = 2


class GeometryDecoderModel(BaseGeoDistillModel):

    FOCAL_GAMMA = 2.0
    CLASS_WEIGHTS = torch.tensor([1.0] * OCC_NUM_CLASSES)

    def __init__(self, lidar_ckpt_path=DEFAULT_LIDAR_CKPT_PATH, **kwargs):
        super().__init__(**kwargs)
        self.data_return_lidar = True
        self.data_use_cbgs = True

        self.occ_pc_range = OCC_PC_RANGE
        self.occ_voxel_size_xy = OCC_VOXEL_SIZE_XY
        self.occ_voxel_size_z = OCC_VOXEL_SIZE_Z

        occ_head_conf = dict(
            in_channels=512,  # CenterPoint SECONDFPN output (256 + 256)
            mid_channels=256,
            nz=OCC_NZ,
            num_classes=OCC_NUM_CLASSES,
            upsample_factor=1,
        )
        self.model = CenterPoint(build_centerpoint_lidar_conf(),
                                 occ_head_conf,
                                 lidar_ckpt_path=lidar_ckpt_path)

        self.occ_head_lr = 1e-3
        self.occ_head_wd = 1e-4

    def training_step(self, batch):
        # collate_fn_raytrace: 3 = img_metas, 6 = lidar points (ego),
        #                      7 = binary GT (ego), 8 = semantic GT (ego)
        img_metas = batch[3]
        lidar_pts = batch[6]
        binary_gt = batch[7]
        semantic_gt = batch[8]
        if torch.cuda.is_available():
            lidar_pts = lidar_pts.cuda()
            binary_gt = binary_gt.cuda()
            semantic_gt = semantic_gt.cuda()

        R, t = build_lidar2ego(img_metas,
                               device=lidar_pts.device,
                               dtype=torch.float32)
        lidar_pts = ego_points_to_lidar(lidar_pts, R, t)  # ego -> LIDAR_TOP

        with torch.cuda.amp.autocast():
            bev_feat = self.model.extract_bev_feat(lidar_pts)  # LIDAR frame
            bev_feat = warp_bev_lidar_to_ego(bev_feat, R, t,
                                             self.occ_pc_range)  # -> ego
            occ_preds = self.model.occ_head(bev_feat)
            losses = CenterPoint.get_occ_loss(
                occ_preds,
                binary_gt,
                semantic_gt=semantic_gt,
                binary_weight=1.0,
                semantic_weight=1.0,
                dice_weight=1.0,
                focal_gamma=self.FOCAL_GAMMA,
                class_weights=self.CLASS_WEIGHTS,
            )

        for k, v in losses.items():
            self.log(f'occ_{k}', v)
        return losses['total']

    def train_dataloader(self):
        train_dataset = NuscDetRaytraceDataset(
            occ_pc_range=self.occ_pc_range,
            occ_voxel_size_z=self.occ_voxel_size_z,
            occ_voxel_size_xy=self.occ_voxel_size_xy,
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
            return_depth=False,
            return_lidar=self.data_return_lidar,
            use_fusion=self.use_fusion,
        )
        return torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.batch_size_per_device,
            num_workers=2,
            drop_last=True,
            shuffle=True,
            collate_fn=partial(collate_fn_raytrace,
                               is_return_depth=False,
                               is_return_lidar=self.data_return_lidar),
            sampler=None,
        )

    def configure_optimizers(self):
        # Only the decoder is trained; constant learning rate.
        return torch.optim.AdamW(self.model.occ_head.parameters(),
                                 lr=self.occ_head_lr,
                                 weight_decay=self.occ_head_wd)

    @staticmethod
    def add_model_specific_args(parent_parser):  # pragma: no-cover
        parser = parent_parser
        parser.add_argument('--exp-name', type=str, default=EXP_NAME)
        parser.add_argument('--lidar-ckpt-path',
                            type=str,
                            default=DEFAULT_LIDAR_CKPT_PATH,
                            help='pretrained CenterPoint teacher')
        return parser


if __name__ == '__main__':
    run_cli(GeometryDecoderModel,
            use_ema=True,
            extra_trainer_config_args={'epochs': MAX_EPOCHS})
