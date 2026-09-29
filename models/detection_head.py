import math

import torch
from torch import nn
import torch.nn.functional as F


class DetectionHead(nn.Module):
    """
    Anchor-free dense detection head.

    Each FPN location predicts:
      - class logits
      - box distances: left, top, right, bottom
      - centerness

    V4 change:
      - Box regression is initialized to approximately
        2 feature-map cells instead of 4.
      - Softplus keeps predicted box distances positive.
    """

    def __init__(
        self,
        channels=96,
        num_classes=20,
        hidden=96,
    ):
        super().__init__()

        self.num_classes = num_classes

        def tower():
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    hidden,
                    3,
                    padding=1,
                ),
                nn.GroupNorm(
                    8,
                    hidden,
                ),
                nn.ReLU(
                    inplace=True,
                ),
                nn.Conv2d(
                    hidden,
                    hidden,
                    3,
                    padding=1,
                ),
                nn.GroupNorm(
                    8,
                    hidden,
                ),
                nn.ReLU(
                    inplace=True,
                ),
            )

        # Separate classification and box towers.
        self.cls_tower = nn.ModuleList(
            [
                tower()
                for _ in range(3)
            ]
        )

        self.box_tower = nn.ModuleList(
            [
                tower()
                for _ in range(3)
            ]
        )

        # Classification prediction.
        self.cls_pred = nn.ModuleList(
            [
                nn.Conv2d(
                    hidden,
                    num_classes,
                    1,
                )
                for _ in range(3)
            ]
        )

        # Box distance prediction.
        self.box_pred = nn.ModuleList(
            [
                nn.Conv2d(
                    hidden,
                    4,
                    1,
                )
                for _ in range(3)
            ]
        )

        # Centerness prediction.
        self.ctr_pred = nn.ModuleList(
            [
                nn.Conv2d(
                    hidden,
                    1,
                    1,
                )
                for _ in range(3)
            ]
        )

        # ---------------------------------------------------------
        # V4 initialization
        # ---------------------------------------------------------
        #
        # Softplus(x) ~= 2 when:
        #
        # x = log(exp(2) - 1)
        #
        # Therefore the initial predicted box distance is
        # approximately 2 feature-map cells.
        #
        box_bias = math.log(
            math.exp(2.0) - 1.0
        )

        for layer in self.box_pred:
            nn.init.constant_(
                layer.bias,
                box_bias,
            )

    def forward(self, pyramid):
        outputs = {}

        for i, level in enumerate(
            ("p3", "p4", "p5")
        ):
            x = pyramid[level]

            # Classification branch.
            c = self.cls_tower[i](x)

            # Box + centerness branch.
            b = self.box_tower[i](x)

            # Positive box distances.
            box = F.softplus(
                self.box_pred[i](b)
            )

            outputs[level] = {
                "cls": self.cls_pred[i](c),

                "box": box,

                "center": self.ctr_pred[i](b),
            }

        return outputs


class SharedDetectionHead(nn.Module):
    """
    Anchor-free dense detection head with shared weights across pyramid levels.
    
    Features:
      - Shared classification and box/centerness towers across all feature levels
      - Learnable per-level scale factor s_i for box distance prediction (standard FCOS)
      - Depthwise-separable conv option (use_dw=True) for ultra-lightweight edge deployment
      - Arbitrary pyramid levels supported (e.g. ['p3', 'p4', 'p5'] or ['p2', 'p3', 'p4', 'p5'])
      - Same output dictionary structure {level: {"cls": ..., "box": ..., "center": ...}}
    """
    def __init__(
        self,
        channels=96,
        num_classes=20,
        hidden=96,
        use_dw=False,
    ):
        super().__init__()
        self.num_classes = num_classes

        def make_block(in_c, out_c):
            if use_dw:
                return nn.Sequential(
                    nn.Conv2d(in_c, in_c, 3, padding=1, groups=in_c, bias=False),
                    nn.Conv2d(in_c, out_c, 1, bias=False),
                    nn.GroupNorm(8, out_c),
                    nn.ReLU(inplace=True),
                )
            else:
                return nn.Sequential(
                    nn.Conv2d(in_c, out_c, 3, padding=1),
                    nn.GroupNorm(8, out_c),
                    nn.ReLU(inplace=True),
                )

        # Single shared classification tower
        self.cls_tower = nn.Sequential(
            make_block(channels, hidden),
            make_block(hidden, hidden),
        )

        # Single shared box and centerness tower
        self.box_tower = nn.Sequential(
            make_block(channels, hidden),
            make_block(hidden, hidden),
        )

        self.cls_pred = nn.Conv2d(hidden, num_classes, 1)
        self.box_pred = nn.Conv2d(hidden, 4, 1)
        self.ctr_pred = nn.Conv2d(hidden, 1, 1)

        # Learnable scale per level (initialized to 1.0)
        # Using nn.ParameterDict so scales are indexed by level name ("p2", "p3", etc.)
        self.scales = nn.ParameterDict()

        # V4 initialization
        box_bias = math.log(math.exp(2.0) - 1.0)
        nn.init.constant_(self.box_pred.bias, box_bias)
        nn.init.constant_(self.ctr_pred.bias, 0.0)
        # Focal loss prior initialization for classification
        nn.init.constant_(self.cls_pred.bias, -math.log((1.0 - 0.01) / 0.01))

    def forward(self, pyramid):
        outputs = {}
        for level, x in pyramid.items():
            if level not in self.scales:
                # Register scale on the fly if new level encountered
                self.scales[level] = nn.Parameter(torch.tensor(1.0, device=x.device))

            c = self.cls_tower(x)
            b = self.box_tower(x)

            scale = self.scales[level]
            box = F.softplus(self.box_pred(b) * scale)

            outputs[level] = {
                "cls": self.cls_pred(c),
                "box": box,
                "center": self.ctr_pred(b),
            }
        return outputs

