import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, Subset
from data import VOCDataset, collate_fn
from models.detector import MobileViTDetector
from evaluation.voc_map import compute_map

def test_evaluation_pipeline():
    print("Testing evaluation pipeline with EMA vs raw weights and multi-resolution...")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    ckpt_path = "checkpoints/v4_224_07plus12_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    assert "model" in ckpt
    assert "model_ema" in ckpt
    
    # Run on a tiny 5-image subset for smoke testing
    ds_224 = VOCDataset("datasets/VOCdevkit/VOC2012", split="val", image_size=224, augment=False)
    subset_224 = Subset(ds_224, range(5))
    loader_224 = DataLoader(subset_224, batch_size=1, collate_fn=collate_fn)
    
    model = MobileViTDetector(num_classes=20).to(device).eval()
    
    # Test EMA
    model.load_state_dict(ckpt["model_ema"])
    map_ema, _ = compute_map(model, loader_224, device, image_size=224)
    print(f"  224px EMA smoke test mAP: {map_ema:.4f}")
    assert 0.0 <= map_ema <= 1.0
    
    # Test Raw
    model.load_state_dict(ckpt["model"])
    map_raw, _ = compute_map(model, loader_224, device, image_size=224)
    print(f"  224px Raw smoke test mAP: {map_raw:.4f}")
    assert 0.0 <= map_raw <= 1.0
    
    # Test at 320px
    ds_320 = VOCDataset("datasets/VOCdevkit/VOC2012", split="val", image_size=320, augment=False)
    subset_320 = Subset(ds_320, range(5))
    loader_320 = DataLoader(subset_320, batch_size=1, collate_fn=collate_fn)
    model.load_state_dict(ckpt["model_ema"])
    map_320, _ = compute_map(model, loader_320, device, image_size=320)
    print(f"  320px EMA smoke test mAP: {map_320:.4f}")
    assert 0.0 <= map_320 <= 1.0
    
    print("test_evaluation_pipeline PASSED!\n")

if __name__ == "__main__":
    test_evaluation_pipeline()
