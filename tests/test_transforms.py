import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from data.transforms import build_train_transforms, build_val_transforms, _self_test

def test_transforms_integrity():
    print("Testing data transforms integrity...")
    # Run 500 trials across various image sizes
    for size in [224, 320, 384]:
        _self_test(trials=200, image_size=size)
    print("All transform integrity tests PASSED!\n")

if __name__ == "__main__":
    test_transforms_integrity()
