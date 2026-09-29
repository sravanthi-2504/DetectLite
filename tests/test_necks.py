import torch
from models.detector import MobileViTDetector
from models.losses_fcos import detection_loss
from utils.boxes import decode_predictions

def test_all_architectures():
    print("Testing all detector configurations (FPN, BiFPN, PAFPN, P2BiFPN)...")
    configs = [
        ("Baseline: FPN + Unshared Head", {"neck": "fpn", "head_type": "unshared", "neck_channels": 96}),
        ("FPN + Shared Head", {"neck": "fpn", "head_type": "shared", "neck_channels": 96}),
        ("BiFPN + Shared Head", {"neck": "bifpn", "head_type": "shared", "neck_channels": 96}),
        ("PAFPN + Shared Head", {"neck": "pafpn", "head_type": "shared", "neck_channels": 96}),
        ("P2-BiFPN + Shared Head (DW)", {"neck": "p2_bifpn", "head_type": "shared", "neck_channels": 64, "use_dw_head": True}),
    ]

    images = torch.randn(2, 3, 320, 320)
    targets = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 250.0, 250.0]]),
            "labels": torch.tensor([1, 5])
        },
        {
            "boxes": torch.tensor([[30.0, 40.0, 120.0, 200.0]]),
            "labels": torch.tensor([14])
        }
    ]

    for name, kwargs in configs:
        model = MobileViTDetector(num_classes=20, pretrained_backbone=False, **kwargs)
        model.train()
        outputs = model(images)
        
        # Check output levels
        expected_levels = {"p2", "p3", "p4", "p5"} if "p2" in kwargs["neck"] else {"p3", "p4", "p5"}
        assert set(outputs.keys()) == expected_levels, f"Levels mismatch: {set(outputs.keys())} vs {expected_levels}"
        
        # Check loss and backward
        loss = detection_loss(outputs, targets, image_size=320)
        assert torch.isfinite(loss), f"Loss non-finite for {name}: {loss}"
        loss.backward()

        # Check decode_predictions
        model.eval()
        with torch.no_grad():
            eval_outputs = model(images)
            boxes, scores, labels = decode_predictions(eval_outputs, image_size=320)
            assert len(boxes) == 2, f"Expected 2 image outputs, got {len(boxes)}"

        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  {name:<36}: OK (Params: {params:.3f}M, Loss: {float(loss):.4f})")

    print("test_all_architectures PASSED!")

if __name__ == "__main__":
    test_all_architectures()
