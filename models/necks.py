"""
models/necks.py -- Feature Pyramid Networks for DetectLite.

Provides:
  - FPN: Standard top-down FPN (P3, P4, P5) matching baseline.
  - LightweightPAFPN: Top-down + bottom-up path aggregation with depthwise-separable convs.
  - LightweightBiFPN: Bidirectional feature pyramid network with weighted fusion (EfficientDet-style).
  - LightweightP2BiFPN: 4-level BiFPN incorporating high-resolution stride-4 feature (f2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """3x3 depthwise conv followed by 1x1 pointwise conv, GroupNorm, and ReLU."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.gn = nn.GroupNorm(8, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.gn(self.pw(self.dw(x))))


class FPN(nn.Module):
    """Standard top-down Feature Pyramid Network for MobileViT-XS features (P3, P4, P5)."""
    def __init__(self, in_channels=(64, 80, 384), out_channels=96):
        super().__init__()
        self.lateral3 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.lateral4 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.lateral5 = nn.Conv2d(in_channels[2], out_channels, 1)

        self.smooth3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, features):
        c3, c4, c5 = features["f3"], features["f4"], features["f5"]

        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(
            p5, size=c4.shape[-2:], mode="nearest"
        )
        p3 = self.lateral3(c3) + F.interpolate(
            p4, size=c3.shape[-2:], mode="nearest"
        )

        return {
            "p3": self.smooth3(p3),
            "p4": self.smooth4(p4),
            "p5": self.smooth5(p5),
        }


class LightweightBiFPN(nn.Module):
    """
    Lightweight Bidirectional Feature Pyramid Network (BiFPN).
    Uses fast normalized fusion weights and depthwise separable convolutions
    to achieve bidirectional feature flow at lower compute than standard FPN.
    """
    def __init__(self, in_channels=(64, 80, 384), out_channels=96):
        super().__init__()
        self.p3_in = nn.Conv2d(in_channels[0], out_channels, 1)
        self.p4_in = nn.Conv2d(in_channels[1], out_channels, 1)
        self.p5_in = nn.Conv2d(in_channels[2], out_channels, 1)

        # Top-down fusion
        self.p4_td = DepthwiseSeparableConv(out_channels, out_channels)
        self.p3_out = DepthwiseSeparableConv(out_channels, out_channels)

        # Bottom-up fusion
        self.p4_out = DepthwiseSeparableConv(out_channels, out_channels)
        self.p5_out = DepthwiseSeparableConv(out_channels, out_channels)

        # Fast normalized fusion weights (ReLU + eps normalization ensures positive weights)
        self.w_p4_td = nn.Parameter(torch.ones(2))
        self.w_p3_out = nn.Parameter(torch.ones(2))
        self.w_p4_out = nn.Parameter(torch.ones(3))
        self.w_p5_out = nn.Parameter(torch.ones(2))
        self.eps = 1e-4

    def forward(self, features):
        c3, c4, c5 = features["f3"], features["f4"], features["f5"]
        p3_in = self.p3_in(c3)
        p4_in = self.p4_in(c4)
        p5_in = self.p5_in(c5)

        # Top-down pathway
        w1 = F.relu(self.w_p4_td) / (torch.sum(F.relu(self.w_p4_td)) + self.eps)
        p4_td = self.p4_td(
            w1[0] * p4_in + w1[1] * F.interpolate(p5_in, size=p4_in.shape[-2:], mode="nearest")
        )

        w2 = F.relu(self.w_p3_out) / (torch.sum(F.relu(self.w_p3_out)) + self.eps)
        p3_out = self.p3_out(
            w2[0] * p3_in + w2[1] * F.interpolate(p4_td, size=p3_in.shape[-2:], mode="nearest")
        )

        # Bottom-up pathway
        w3 = F.relu(self.w_p4_out) / (torch.sum(F.relu(self.w_p4_out)) + self.eps)
        p4_down = F.max_pool2d(p3_out, kernel_size=2)
        p4_out = self.p4_out(
            w3[0] * p4_in + w3[1] * p4_td + w3[2] * p4_down
        )

        w4 = F.relu(self.w_p5_out) / (torch.sum(F.relu(self.w_p5_out)) + self.eps)
        p5_down = F.max_pool2d(p4_out, kernel_size=2)
        p5_out = self.p5_out(
            w4[0] * p5_in + w4[1] * p5_down
        )

        return {"p3": p3_out, "p4": p4_out, "p5": p5_out}


class LightweightPAFPN(nn.Module):
    """
    Path Aggregation Feature Pyramid Network (PAFPN).
    Augments standard top-down FPN with a bottom-up path to shorten information
    flow between low-level edge features and high-level semantics.
    """
    def __init__(self, in_channels=(64, 80, 384), out_channels=96):
        super().__init__()
        self.lat3 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.lat4 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.lat5 = nn.Conv2d(in_channels[2], out_channels, 1)

        self.smooth3 = DepthwiseSeparableConv(out_channels, out_channels)
        self.smooth4 = DepthwiseSeparableConv(out_channels, out_channels)

        self.down4 = DepthwiseSeparableConv(out_channels, out_channels)
        self.down5 = DepthwiseSeparableConv(out_channels, out_channels)

    def forward(self, features):
        c3, c4, c5 = features["f3"], features["f4"], features["f5"]

        # Top-down
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")

        p3_out = self.smooth3(p3)
        p4_td = self.smooth4(p4)

        # Bottom-up
        p4_out = p4_td + self.down4(F.max_pool2d(p3_out, 2))
        p5_out = p5 + self.down5(F.max_pool2d(p4_out, 2))

        return {"p3": p3_out, "p4": p4_out, "p5": p5_out}


class LightweightP2BiFPN(nn.Module):
    """
    4-level BiFPN (P2, P3, P4, P5) incorporating stride-4 feature (f2).
    Directly targets small-object bottlenecks (bottle, chair, pottedplant)
    by providing 4x higher spatial resolution at P2 level while keeping compute
    lightweight via depthwise-separable convolutions.
    """
    def __init__(self, in_channels=(48, 64, 80, 384), out_channels=64):
        super().__init__()
        self.p2_in = nn.Conv2d(in_channels[0], out_channels, 1)
        self.p3_in = nn.Conv2d(in_channels[1], out_channels, 1)
        self.p4_in = nn.Conv2d(in_channels[2], out_channels, 1)
        self.p5_in = nn.Conv2d(in_channels[3], out_channels, 1)

        # Top-down fusion
        self.p4_td = DepthwiseSeparableConv(out_channels, out_channels)
        self.p3_td = DepthwiseSeparableConv(out_channels, out_channels)
        self.p2_out = DepthwiseSeparableConv(out_channels, out_channels)

        # Bottom-up fusion
        self.p3_out = DepthwiseSeparableConv(out_channels, out_channels)
        self.p4_out = DepthwiseSeparableConv(out_channels, out_channels)
        self.p5_out = DepthwiseSeparableConv(out_channels, out_channels)

        # Normalized weights
        self.w_p4_td = nn.Parameter(torch.ones(2))
        self.w_p3_td = nn.Parameter(torch.ones(2))
        self.w_p2_out = nn.Parameter(torch.ones(2))
        self.w_p3_out = nn.Parameter(torch.ones(3))
        self.w_p4_out = nn.Parameter(torch.ones(3))
        self.w_p5_out = nn.Parameter(torch.ones(2))
        self.eps = 1e-4

    def forward(self, features):
        c2, c3, c4, c5 = features["f2"], features["f3"], features["f4"], features["f5"]
        p2_in = self.p2_in(c2)
        p3_in = self.p3_in(c3)
        p4_in = self.p4_in(c4)
        p5_in = self.p5_in(c5)

        # Top-down
        w_td4 = F.relu(self.w_p4_td) / (torch.sum(F.relu(self.w_p4_td)) + self.eps)
        p4_td = self.p4_td(
            w_td4[0] * p4_in + w_td4[1] * F.interpolate(p5_in, size=p4_in.shape[-2:], mode="nearest")
        )

        w_td3 = F.relu(self.w_p3_td) / (torch.sum(F.relu(self.w_p3_td)) + self.eps)
        p3_td = self.p3_td(
            w_td3[0] * p3_in + w_td3[1] * F.interpolate(p4_td, size=p3_in.shape[-2:], mode="nearest")
        )

        w_out2 = F.relu(self.w_p2_out) / (torch.sum(F.relu(self.w_p2_out)) + self.eps)
        p2_out = self.p2_out(
            w_out2[0] * p2_in + w_out2[1] * F.interpolate(p3_td, size=p2_in.shape[-2:], mode="nearest")
        )

        # Bottom-up
        w_out3 = F.relu(self.w_p3_out) / (torch.sum(F.relu(self.w_p3_out)) + self.eps)
        p3_out = self.p3_out(
            w_out3[0] * p3_in + w_out3[1] * p3_td + w_out3[2] * F.max_pool2d(p2_out, 2)
        )

        w_out4 = F.relu(self.w_p4_out) / (torch.sum(F.relu(self.w_p4_out)) + self.eps)
        p4_out = self.p4_out(
            w_out4[0] * p4_in + w_out4[1] * p4_td + w_out4[2] * F.max_pool2d(p3_out, 2)
        )

        w_out5 = F.relu(self.w_p5_out) / (torch.sum(F.relu(self.w_p5_out)) + self.eps)
        p5_out = self.p5_out(
            w_out5[0] * p5_in + w_out5[1] * F.max_pool2d(p4_out, 2)
        )

        return {"p2": p2_out, "p3": p3_out, "p4": p4_out, "p5": p5_out}


def build_neck(neck_type="fpn", in_channels=None, out_channels=96):
    """Factory function for necks."""
    neck_type = neck_type.lower()
    if neck_type == "fpn":
        in_ch = in_channels or (64, 80, 384)
        return FPN(in_channels=in_ch, out_channels=out_channels)
    elif neck_type == "bifpn":
        in_ch = in_channels or (64, 80, 384)
        return LightweightBiFPN(in_channels=in_ch, out_channels=out_channels)
    elif neck_type == "pafpn":
        in_ch = in_channels or (64, 80, 384)
        return LightweightPAFPN(in_channels=in_ch, out_channels=out_channels)
    elif neck_type in ("p2_bifpn", "p2bifpn"):
        in_ch = in_channels or (48, 64, 80, 384)
        return LightweightP2BiFPN(in_channels=in_ch, out_channels=out_channels)
    else:
        raise ValueError(f"Unknown neck type: {neck_type}. Expected one of ['fpn', 'bifpn', 'pafpn', 'p2_bifpn']")
