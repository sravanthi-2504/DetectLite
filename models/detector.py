import torch
from torch import nn

from models.mobilevit_backbone import MobileViTBackbone
from models.fpn import FPN
from models.necks import build_neck
from models.detection_head import DetectionHead, SharedDetectionHead


class MobileViTDetector(nn.Module):
    def __init__(
        self,
        num_classes=20,
        backbone_mode="x_small",
        pretrained_backbone=True,
        drop_rate=0.1,
        drop_path_rate=0.1,
        neck="fpn",
        head_type="unshared",
        neck_channels=96,
        use_dw_head=False,
    ):
        super().__init__()
        self.backbone = MobileViTBackbone(
            mode=backbone_mode,
            pretrained=pretrained_backbone,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
        self.neck_type = neck.lower()
        self.head_type = head_type.lower()

        # In-channels from MobileViT-XS:
        # f1: 32, f2: 48, f3: 64, f4: 80, f5: 384
        if self.neck_type in ("p2_bifpn", "p2bifpn"):
            in_channels = (48, 64, 80, 384)
            self.fpn = build_neck(self.neck_type, in_channels=in_channels, out_channels=neck_channels)
        elif self.neck_type in ("bifpn", "pafpn"):
            in_channels = (64, 80, 384)
            self.fpn = build_neck(self.neck_type, in_channels=in_channels, out_channels=neck_channels)
        else: # Standard FPN
            self.fpn = FPN(in_channels=(64, 80, 384), out_channels=neck_channels)

        if self.head_type == "shared":
            self.head = SharedDetectionHead(
                channels=neck_channels,
                num_classes=num_classes,
                hidden=neck_channels,
                use_dw=use_dw_head,
            )
        else:
            self.head = DetectionHead(channels=neck_channels, num_classes=num_classes)

    def forward(self, images):
        features = self.backbone(images)
        pyramid = self.fpn(features)
        predictions = self.head(pyramid)
        return predictions

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True
