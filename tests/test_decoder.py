import torch
import torch.nn.functional as F
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.boxes import decode_predictions

def test_decoder_multi_resolution():
    print("Running test_decoder_multi_resolution...")
    strides = {"p3": 8, "p4": 16, "p5": 32}
    
    for res in [224, 320, 384, 448]:
        outputs = {}
        for level, stride in strides.items():
            h = res // stride
            w = res // stride
            cls = torch.randn(1, 20, h, w) + 2.0  # high confidence to ensure detections exist
            center = torch.randn(1, 1, h, w) + 2.0
            # Generate large box distances that would easily exceed 224 if res > 224
            box = torch.full((1, 4, h, w), 5.0)  # distance = 5 cells * stride
            outputs[level] = {"cls": cls, "center": center, "box": box}
            
        boxes, scores, labels = decode_predictions(outputs, score_threshold=0.01, image_size=res)
        assert len(boxes) == 1
        b = boxes[0]
        assert b.numel() > 0, f"No boxes predicted for resolution {res}"
        
        # Assert no coordinates negative
        assert (b >= 0.0).all(), f"Found negative box coordinates at res {res}: {b.min()}"
        # Assert coordinates do not exceed resolution
        assert (b <= float(res) + 1e-4).all(), f"Found box coordinates exceeding {res}: {b.max()}"
        
        # Crucial check: for res > 224, make sure boxes ARE capable of exceeding 224.0!
        if res > 224:
            max_coord = float(b.max().item())
            assert max_coord > 224.0, (
                f"Resolution {res}: Max coordinate was {max_coord:.2f} <= 224.0! "
                "Decoder is still truncating at 224!"
            )
            print(f"  Res {res}: Max coordinate = {max_coord:.2f} (successfully > 224.0, clamp <= {res})")
        else:
            print(f"  Res {res}: Max coordinate = {float(b.max().item()):.2f} (valid <= 224.0)")

    print("test_decoder_multi_resolution PASSED!\n")

def test_decoder_implicit_resolution():
    print("Running test_decoder_implicit_resolution (image_size=None)...")
    strides = {"p3": 8, "p4": 16, "p5": 32}
    res = 320
    outputs = {}
    for level, stride in strides.items():
        h = res // stride
        w = res // stride
        cls = torch.randn(1, 20, h, w) + 2.0
        center = torch.randn(1, 1, h, w) + 2.0
        box = torch.full((1, 4, h, w), 5.0)
        outputs[level] = {"cls": cls, "center": center, "box": box}
        
    # Calling with image_size=None should automatically deduce 320 from h * stride
    boxes, _, _ = decode_predictions(outputs, score_threshold=0.01, image_size=None)
    b = boxes[0]
    max_coord = float(b.max().item())
    assert max_coord > 224.0, f"Implicit decoding truncated at {max_coord}"
    assert max_coord <= 320.0 + 1e-4, f"Implicit decoding exceeded 320: {max_coord}"
    print(f"  Implicit Res 320: Max coordinate = {max_coord:.2f} (valid and > 224.0)")
    print("test_decoder_implicit_resolution PASSED!\n")

if __name__ == "__main__":
    test_decoder_multi_resolution()
    test_decoder_implicit_resolution()
