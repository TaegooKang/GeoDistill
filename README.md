# GeoDistill: Distilling Volumetric Scene Geometry for Camera-Only 3D Object Detection

Jongkyung Im<sup>\*</sup>, Taegoo Kang<sup>\*</sup>, Jung Uk Kim<sup>†</sup>, Sung-Ho Bae<sup>†</sup>

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors

<!-- TODO: add paper / arXiv link -->
**AAAI 2027** | [Paper](TODO) | [Supplementary](TODO)

## News

<!-- TODO: uncomment and set the date when the code is released
- **[2026.12.xx]** Code for the ResNet-50 and ResNet-101 settings, the Stage I geometry decoder and the ResNet-101
  GeoDistill (BEVDepth) checkpoint are released. The ResNet-50 checkpoint will be released soon.
-->
- **[2026.12.01]** GeoDistill has been accepted to **AAAI 2027**! 🎉

## Overview

<p align="center">
  <img src="figures/Figure2_Overview.png" width="100%" alt="GeoDistill overview">
</p>

Camera-only 3D object detectors still lag far behind LiDAR-based ones, mainly because images give only indirect cues
about 3D geometry. Cross-modal knowledge distillation (KD) narrows this gap by letting a LiDAR teacher supervise a
camera student. Existing methods transfer BEV features, detection responses or depth cues. None of these states
explicitly which parts of the 3D space are occupied or free, or how objects extend vertically.

**GeoDistill** distills this volumetric scene geometry directly. LiDAR and camera features live in different
representation spaces, so instead of matching them, GeoDistill decodes both into the same 3D occupancy grid and aligns
the decoded occupancy voxel by voxel.

- **Stage I: learn to read geometry from the teacher.** A lightweight geometry decoder is trained on the BEV features
  of a frozen LiDAR teacher (CenterPoint) to predict 3D semantic occupancy. The targets are ray-traced on the fly from
  the LiDAR sweeps and the GT boxes, and voxels that no ray observes are marked unknown and ignored. No occupancy
  annotation is needed.
- **Stage II: transfer the geometry to the camera student.** The decoder is copied and frozen, then applied to the BEV
  features of both the teacher and the camera student (BEVDepth). The student learns to reproduce the teacher's soft
  occupancy distribution (KL divergence + soft Dice) on observed voxels. The decoder is fixed, so the geometric
  readout cannot drift; only the student representation is optimized.

The alignment happens in the decoded occupancy space rather than on raw features. GeoDistill is therefore complementary
to feature and response distillation and can be added to existing KD frameworks. In this repository it is trained
together with both, as shown in the figure. The teacher and the decoder are used only during training, so inference
runs the camera student alone, at no extra cost.

On nuScenes val, GeoDistill improves BEVDepth by **+6.4 mAP / +5.7 NDS** with ResNet-50 and **+5.9 / +7.0** with
ResNet-101, and adds **+0.6–1.4 mAP** when plugged into existing KD frameworks.

## Main Results (nuScenes val, paper)

| Method | Backbone | Image size | mAP | NDS |
| --- | --- | --- | --- | --- |
| BEVDepth (reproduced) | ResNet-50 | 256×704 | 36.2 | 47.5 |
| **GeoDistill** | ResNet-50 | 256×704 | **42.6** | **53.2** |
| BEVDepth | ResNet-101 | 512×1408 | 40.6 | 49.0 |
| **GeoDistill** | ResNet-101 | 512×1408 | **46.5** | **56.0** |

Numbers are as reported in the paper. This repository provides both GeoDistill settings (BEVDepth student, 5 frames,
CBGS, 8 epochs). The checkpoints are listed in the [Model Zoo](#model-zoo).

## Model Zoo

| Model | Description | Download | mAP | NDS |
| --- | --- | --- | --- | --- |
| CenterPoint | LiDAR teacher (voxel 0.1 m, frozen) | [centerpoint.pth](https://github.com/TaegooKang/GeoDistill/releases/download/v1.0/centerpoint.pth) | – | – |
| Geometry decoder | Stage I decoder (CBGS, 2 epochs) | [geometry_decoder.pth](https://github.com/TaegooKang/GeoDistill/releases/download/v1.0/geometry_decoder.pth) | – | – |
| GeoDistill (BEVDepth) | ResNet-50, 256×704, CBGS, 8 epochs | TBD | 42.6 | 53.2 |
| GeoDistill (BEVDepth) | ResNet-101, 512×1408, CBGS, 8 epochs | [geodistill_bevdepth_r101_cbgs_e8.pth](https://github.com/TaegooKang/GeoDistill/releases/download/v1.0/geodistill_bevdepth_r101_cbgs_e8.pth) | 46.5 | 56.0 |

mAP / NDS are on nuScenes val, as reported in the paper. The ResNet-50 checkpoint will be released soon.
The student checkpoints are the EMA models after 8 epochs. They contain only the camera student; the frozen teacher is
loaded from `pretrained/centerpoint.pth`.

## Installation

The code was tested with Python 3.8, PyTorch 2.0.1 + CUDA 11.8, mmcv-full 1.7.0, mmdet 2.28.2,
mmsegmentation 0.30.0, mmdet3d 1.0.0rc4 and PyTorch Lightning 1.6.0 on NVIDIA H100 GPUs.

**1. Create a conda environment named `geodistill`**

```bash
conda create -n geodistill python=3.8.20 -y
conda activate geodistill
```

**2. Install the CUDA 11.8 toolkit and a host compiler inside the environment**

mmcv-full and the voxel-pooling ops of this repository are compiled from source.

```bash
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit -y
conda install -c conda-forge gcc_linux-64=11.4 gxx_linux-64=11.4 python=3.8.20 -y
python --version   # must print "Python 3.8.20", not GraalVM
```

Keep `python=3.8.20` in the compiler install command. Without it, conda-forge may replace CPython with GraalPy 3.8.5,
and the extension builds below then fail.

**3. Install PyTorch 2.0.1 (CUDA 11.8)**

```bash
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install "pip<24.1" setuptools==59.5.0 numpy==1.23.5 ninja
```

**4. Set the build environment**

Run this in every new shell in which you build CUDA code (steps 5–8). Set `TORCH_CUDA_ARCH_LIST` to the compute
capability of your GPUs (e.g. `8.0` for A100, `8.6` for RTX 3090, `8.9` for RTX 4090, `9.0` for H100).

```bash
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=$CXX
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
```

**5. Install mmcv-full, mmdet and mmsegmentation**

```bash
MMCV_WITH_OPS=1 pip install mmcv-full==1.7.0 --no-binary mmcv-full --no-build-isolation -v
pip install mmdet==2.28.2 mmsegmentation==0.30.0
```

**6. Clone this repository**

```bash
git clone https://github.com/TaegooKang/GeoDistill.git
cd GeoDistill
```

**7. Install mmdet3d v1.0.0rc4**

```bash
git clone -b v1.0.0rc4 https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
pip install -v -e . --no-build-isolation
cd ..
```

**8. Install the requirements and GeoDistill**

```bash
pip install -r requirements.txt
python setup.py develop
```

`pip` may warn that mmdet3d pins an older `networkx`; the pinned `networkx==2.8.8` is the version the code was tested
with.

## Data Preparation

**1. Download the [nuScenes](https://www.nuscenes.org/download) dataset (v1.0-trainval, full) and link it into `data/`**

```bash
mkdir -p data
ln -s /path/to/nuscenes ./data/nuScenes
```

The LiDAR sweeps (`samples/LIDAR_TOP`, `sweeps/LIDAR_TOP`) are required: they are the teacher input and the source of
the ray-traced occupancy targets.

**2. Generate the info files**

```bash
python scripts/gen_info.py
```

**3. Generate the LiDAR depth labels (depth supervision of BEVDepth)**

```bash
python scripts/gen_depth_gt.py
```

The data directory should look like this:

```
GeoDistill
├── data
│   └── nuScenes
│       ├── maps
│       ├── samples
│       ├── sweeps
│       ├── v1.0-trainval
│       ├── depth_gt
│       ├── nuscenes_infos_train.pkl
│       └── nuscenes_infos_val.pkl
```

Occupancy targets need no preprocessing. They are ray-traced on the fly in the data loader from the LiDAR points and
the GT boxes.

## Pretrained Weights

Download the weights in the [Model Zoo](#model-zoo) into `pretrained/`:

```shell
mkdir -p pretrained
URL=https://github.com/TaegooKang/GeoDistill/releases/download/v1.0
wget -P pretrained $URL/centerpoint.pth $URL/geometry_decoder.pth $URL/geodistill_bevdepth_r101_cbgs_e8.pth
```

```
GeoDistill
├── pretrained
│   ├── centerpoint.pth                         # LiDAR teacher (required for Stage I and II)
│   ├── geometry_decoder.pth                    # Stage I decoder (required for Stage II, or train it yourself)
│   ├── geodistill_bevdepth_r101_cbgs_e8.pth    # GeoDistill students (only for evaluation)
│   └── geodistill_bevdepth_r50_cbgs_e8.pth     # (TBD)
```

The ImageNet-pretrained ResNet-50 / ResNet-101 of the student is downloaded automatically from torchvision.
Other paths can be passed with `--lidar-ckpt-path` and `--occ-ckpt-path`.

## Training

All commands are run from the repository root. Training uses 4 GPUs with 4 samples per GPU (total batch 16).
The learning rate is fixed (it is **not** scaled with the batch size). With fewer GPUs, keep the total batch at 16 with
gradient accumulation, e.g. `--gpus 2 -b 4 -ga 2`. The EMA is updated once per optimizer step, so this matches the
4-GPU setting.

### Stage I: geometry decoder (optional)

The released `pretrained/geometry_decoder.pth` was trained with this command. To train it yourself:

```bash
python geodistill/exps/nuscenes/geodistill/stage1_geometry_decoder.py \
    --amp_backend native -b 16 --gpus 4
```

The CenterPoint teacher stays frozen and only the decoder is trained (AdamW, lr 1e-3, CBGS, 2 epochs, EMA).
The EMA weights are written to `outputs/stage1_geometry_decoder_cbgs_e2/{epoch}.pth`. Use the last one,
`outputs/stage1_geometry_decoder_cbgs_e2/1.pth`, as the decoder in Stage II:

```bash
--occ-ckpt-path outputs/stage1_geometry_decoder_cbgs_e2/1.pth
```

### Stage II: GeoDistill (BEVDepth, ResNet-50, CBGS, 8 epochs)

```bash
python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r50_cbgs_e8.py \
    --amp_backend native -b 4 --gpus 4 --seed 777
```

Setting: BEVDepth student with a ResNet-50 image backbone at 256×704, 5 frames, 192 BEV channels per frame.
Losses: detection + depth + BEV feature distillation + box-regression response distillation + geometry distillation
(KL ×50 and class-wise soft Dice ×10 through the frozen decoder, on observed voxels only). AdamW with a fixed lr of 4e-4,
CBGS, 8 epochs, EMA.

Outputs in `outputs/geodistill_bevdepth_r50_cbgs_e8/`:

- `{epoch}.pth`: EMA weights after each epoch. **`7.pth` is the final model** and is the checkpoint to evaluate.
- `tb_logs/`: TensorBoard logs. Add `--wandb` to log to Weights & Biases instead.
- `tb_logs/version_*/checkpoints/`: full Lightning checkpoints (with optimizer state). To resume an interrupted run,
  pass one of them with `--ckpt_path`.


### Stage II: GeoDistill (BEVDepth, ResNet-101, 512×1408, CBGS, 8 epochs)

```bash
python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r101_cbgs_e8.py \
    --amp_backend native -b 4 --gpus 4 --seed 10
```

Same teacher, decoder, losses and optimization as ResNet-50. Only the student changes: a ResNet-101 image backbone,
512×1408 input (train-time resize range 0.9–1.1) and 128 BEV channels per frame. Outputs go to
`outputs/geodistill_bevdepth_r101_cbgs_e8/`. 

## Evaluation

Evaluate a released checkpoint, or the final EMA checkpoint of your own run, on the nuScenes val set:

```bash
# ResNet-50 (released checkpoint: TBD)
python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r50_cbgs_e8.py \
    -e --ckpt_path pretrained/geodistill_bevdepth_r50_cbgs_e8.pth -b 4 --gpus 4

python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r50_cbgs_e8.py \
    -e --ckpt_path outputs/geodistill_bevdepth_r50_cbgs_e8/7.pth -b 4 --gpus 4

# ResNet-101
python geodistill/exps/nuscenes/geodistill/stage2_geodistill_bevdepth_r101_cbgs_e8.py \
    -e --ckpt_path pretrained/geodistill_bevdepth_r101_cbgs_e8.pth -b 4 --gpus 4
```

mAP, NDS and the per-class metrics are printed, and `metrics_summary.json` / `metrics_details.json` are written to
`outputs/<exp-name>/` (change the directory with `--exp-name`). Inference uses the camera
student only.

## Repository Structure

```
geodistill
├── exps/nuscenes/geodistill
│   ├── stage1_geometry_decoder.py                  # Stage I
│   ├── stage2_geodistill_bevdepth_r50_cbgs_e8.py   # Stage II training / evaluation (ResNet-50)
│   ├── stage2_geodistill_bevdepth_r101_cbgs_e8.py  # Stage II training / evaluation (ResNet-101)
│   ├── common.py                                   # teacher config, ray-trace datasets, distillation losses
│   └── frame_transform.py                          # LIDAR_TOP <-> ego transforms
├── models
│   ├── geodistill.py                               # BEVDepth student + frozen CenterPoint teacher
│   └── centerpoint.py                              # teacher + decoder, ray-traced occupancy GT, Stage I losses
├── layers, datasets, evaluators, callbacks, ops     # BEVDepth components
scripts                                              # nuScenes info / depth label generation
```

## License

This project is released under the [MIT License](LICENSE). Parts of the code are derived from
[BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth) (MIT License); their copyright notice is kept in
[LICENSE](LICENSE).

## Acknowledgement

This code is built on [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth),
[LabelDistill](https://github.com/sanmin0312/LabelDistill),
[mmdetection3d](https://github.com/open-mmlab/mmdetection3d) and
[CenterPoint](https://github.com/tianweiy/CenterPoint). We thank the authors for releasing their code.

## Citation
```
TBD
```

<!-- ```bibtex
@inproceedings{geodistill2027,
  title     = {GeoDistill: Distilling Volumetric Scene Geometry for Camera-Only 3D Object Detection},
  author    = {Im, Jongkyung and Kang, Taegoo and Kim, Jung Uk and Bae, Sung-Ho},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
``` -->
