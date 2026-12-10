"""GeoDistill Stage II with a ResNet-101 BEVDepth student at 512x1408.

Setting of the paper's main results (Tables 1 and 2, ResNet-101). Identical to
``stage2_geodistill_bevdepth_r50_cbgs_e8.py`` (teacher, Stage I decoder, losses,
optimizer, CBGS, 8 epochs, EMA, 4 GPUs x 4 samples) except for the student:
  * image backbone: ResNet-101 (ImageNet-pretrained, torchvision)
  * input resolution: 512x1408 (2x of 256x704); the train-time resize range is
    (0.9, 1.1) so that the 900x1600 image always covers the 512x1408 crop
  * 128 BEV channels per frame (5 frames, key_idxes [-2,-4,-6,-8])

Train:
    python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r101_cbgs_e8.py \
        --amp_backend native -b 4 --gpus 4 --seed 10
Evaluate (EMA checkpoint written at the end of every epoch):
    python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r101_cbgs_e8.py \
        -e --ckpt_path outputs/geodistill_bevdepth_r101_cbgs_e8/7.pth -b 4 --gpus 4
"""
import copy

from pytorch_lightning.callbacks import ModelCheckpoint

from geodistill.exps.base_cli import run_cli
from geodistill.exps.nuscenes.base_exp import backbone_conf as _backbone_conf
from geodistill.exps.nuscenes.base_exp import ida_aug_conf as _ida_aug_conf
from geodistill.exps.nuscenes.geodistill import \
    stage2_geodistill_bevdepth_r50_cbgs_e8 as r50

EXP_NAME = 'geodistill_bevdepth_r101_cbgs_e8'
MAX_EPOCHS = 8
BEV_FRAME_CHANNELS = 128
FINAL_DIM = (512, 1408)

BACKBONE_CONF = copy.deepcopy(_backbone_conf)
BACKBONE_CONF['final_dim'] = FINAL_DIM
BACKBONE_CONF['img_backbone_conf']['depth'] = 101
BACKBONE_CONF['img_backbone_conf']['init_cfg']['checkpoint'] = (
    'torchvision://resnet101')

IDA_AUG_CONF = copy.deepcopy(_ida_aug_conf)
IDA_AUG_CONF['final_dim'] = FINAL_DIM
IDA_AUG_CONF['resize_lim'] = (0.9, 1.1)


class GeoDistillModel(r50.GeoDistillModel):

    def __init__(self,
                 backbone_conf=BACKBONE_CONF,
                 ida_aug_conf=IDA_AUG_CONF,
                 bev_frame_channels=BEV_FRAME_CHANNELS,
                 **kwargs):
        super().__init__(backbone_conf=backbone_conf,
                         ida_aug_conf=ida_aug_conf,
                         bev_frame_channels=bev_frame_channels,
                         **kwargs)

    @staticmethod
    def add_model_specific_args(parent_parser):  # pragma: no-cover
        parser = r50.GeoDistillModel.add_model_specific_args(parent_parser)
        parser.set_defaults(exp_name=EXP_NAME)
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
