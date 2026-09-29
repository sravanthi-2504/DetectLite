import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from models.losses_fcos import giou_loss, diou_loss, ciou_loss, detection_loss

def test_box_losses():
    print("Testing GIoU, DIoU, CIoU loss implementations...")
    px = torch.tensor([10.0, 20.0, 50.0])
    py = torch.tensor([15.0, 25.0, 55.0])
    
    # Identical pred and target -> should have zero loss (IoU=1)
    target_dist = torch.tensor([[4.0, 4.0, 4.0, 4.0], [5.0, 5.0, 5.0, 5.0], [10.0, 10.0, 10.0, 10.0]])
    pred_dist_perfect = target_dist.clone()
    
    g_zero = giou_loss(pred_dist_perfect, target_dist, px, py)
    d_zero = diou_loss(pred_dist_perfect, target_dist, px, py)
    c_zero = ciou_loss(pred_dist_perfect, target_dist, px, py)
    
    assert torch.allclose(g_zero, torch.zeros_like(g_zero), atol=1e-5), f"GIoU perfect match != 0: {g_zero}"
    assert torch.allclose(d_zero, torch.zeros_like(d_zero), atol=1e-5), f"DIoU perfect match != 0: {d_zero}"
    assert torch.allclose(c_zero, torch.zeros_like(c_zero), atol=1e-5), f"CIoU perfect match != 0: {c_zero}"
    print("  Perfect match: GIoU=0, DIoU=0, CIoU=0 verified!")
    
    # Imperfect match with aspect ratio distortion
    pred_dist_distorted = torch.tensor([[2.0, 8.0, 2.0, 8.0], [1.0, 9.0, 1.0, 9.0], [5.0, 15.0, 5.0, 15.0]], requires_grad=True)
    g_loss = giou_loss(pred_dist_distorted, target_dist, px, py).sum()
    d_loss = diou_loss(pred_dist_distorted, target_dist, px, py).sum()
    c_loss = ciou_loss(pred_dist_distorted, target_dist, px, py).sum()
    
    # CIoU should penalize aspect ratio distortion more than DIoU
    assert c_loss > d_loss, f"CIoU ({c_loss:.4f}) should exceed DIoU ({d_loss:.4f}) on aspect ratio distortion"
    print(f"  Aspect-distorted loss ordering: DIoU={d_loss:.4f} < CIoU={c_loss:.4f} verified!")
    
    # Test backward pass
    c_loss.backward()
    assert pred_dist_distorted.grad is not None
    assert torch.isfinite(pred_dist_distorted.grad).all()
    print("  Gradients: finite and valid backward() verified!")
    
    print("test_box_losses PASSED!\n")

def test_detection_loss_modes():
    print("Testing detection_loss with all regression modes...")
    strides = {"p3": 8, "p4": 16, "p5": 32}
    outputs = {}
    for level, stride in strides.items():
        size = 224 // stride
        outputs[level] = {
            "cls": torch.randn(2, 20, size, size, requires_grad=True),
            "box": torch.nn.functional.softplus(torch.randn(2, 4, size, size, requires_grad=True)),
            "center": torch.randn(2, 1, size, size, requires_grad=True),
        }

    targets = [
        {"boxes": torch.tensor([[20.0, 20.0, 140.0, 160.0], [10.0, 10.0, 40.0, 40.0]]), "labels": torch.tensor([0, 5])},
        {"boxes": torch.tensor([[0.0, 0.0, 224.0, 224.0]]), "labels": torch.tensor([14])},
    ]

    for mode in ["giou", "diou", "ciou"]:
        loss = detection_loss(outputs, targets, box_loss_type=mode)
        assert torch.isfinite(loss), f"Loss for mode {mode} is non-finite"
        loss.backward(retain_graph=True)
        print(f"  detection_loss (mode={mode}): loss={loss.item():.4f} OK")

    print("test_detection_loss_modes PASSED!\n")

if __name__ == "__main__":
    test_box_losses()
    test_detection_loss_modes()
