import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.backbones.resnet import BasicBlock


class OccHead_mlp(nn.Module):
    """3-layer 1x1 Conv MLP (no spatial convolution)."""

    def __init__(self, in_channels=512, mid_channels=256, nz=10, num_classes=1, upsample_factor=1):
        super().__init__()
        self.nz = nz
        self.num_classes = num_classes
        self.upsample_factor = upsample_factor
        out_channels = num_classes * nz

        self.occ_head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            # nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            # nn.BatchNorm2d(mid_channels),
            # nn.ReLU(inplace=True),
            # nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 1),
        )

    def forward(self, bev_feat):
        out = self.occ_head(bev_feat)              # [B, num_classes*nz, H, W]
        if self.upsample_factor > 1:
            out = F.interpolate(
                out, scale_factor=self.upsample_factor, mode='bilinear', align_corners=False)
        B, _, H, W = out.shape
        out = out.view(B, self.num_classes, self.nz, H, W)

        if self.num_classes == 1:
            return out.squeeze(1)
        return out

