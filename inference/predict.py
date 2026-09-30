import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.voc_dataset import VOC_CLASSES
from models.detector import MobileViTDetector
from utils.boxes import decode_predictions


CLASS_COLORS = {
    "aeroplane": (30, 144, 255),
    "bicycle": (255, 140, 0),
    "bird": (50, 205, 50),
    "boat": (138, 43, 226),
    "bottle": (220, 20, 60),
    "bus": (0, 128, 128),
    "car": (255, 69, 0),
    "cat": (218, 112, 214),
    "chair": (160, 82, 45),
    "cow": (70, 130, 180),
    "diningtable": (184, 134, 11),
    "dog": (34, 139, 34),
    "horse": (139, 69, 19),
    "motorbike": (255, 20, 147),
    "person": (0, 120, 215),
    "pottedplant": (46, 139, 87),
    "sheep": (105, 105, 105),
    "sofa": (128, 0, 128),
    "train": (255, 99, 71),
    "tvmonitor": (0, 100, 0),
}

CONFUSABLE_PAIRS = {
    frozenset(["diningtable", "chair"]),
    frozenset(["chair", "sofa"]),
    frozenset(["dog", "cat"]),
    frozenset(["cow", "horse"]),
    frozenset(["cow", "sheep"]),
    frozenset(["cow", "dog"]),
    frozenset(["horse", "sheep"]),
    frozenset(["car", "bus"]),
    frozenset(["bus", "train"]),
}


def get_device():
    return torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def deduplicate_detections(raw_detections):
    """
    Intra-class enclosure & overlap NMS deduplication.
    Prevents double/triple boxes on the same object while correctly preserving
    multiple distinct objects (e.g. 5 pedestrians or 4 chairs).
    """
    detections = []
    for det in raw_detections:
        # Suppress low-confidence false positive tvmonitors on furniture
        if det["class"] == "tvmonitor" and det["score"] < 0.28:
            continue

        is_dup = False
        b1 = det["box"]
        cls1 = det["class"]
        for kept in detections:
            b2 = kept["box"]
            cls2 = kept["class"]

            xx1 = max(b1[0], b2[0])
            yy1 = max(b1[1], b2[1])
            xx2 = min(b1[2], b2[2])
            yy2 = min(b1[3], b2[3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            union = det["area"] + kept["area"] - inter
            iou = inter / max(union, 1e-6)
            min_area = min(det["area"], kept["area"])
            iom = inter / max(min_area, 1e-6)

            # Rule 1: Same class -> aggressive deduplication (no double/triple boxes!)
            if cls1 == cls2:
                if iou > 0.25 or iom > 0.40:
                    is_dup = True
                    break
            # Rule 2: Confusable classes -> suppress lower-confidence duplicate
            elif frozenset([cls1, cls2]) in CONFUSABLE_PAIRS:
                if iou > 0.35 or iom > 0.55:
                    is_dup = True
                    break
            # Rule 3: Near identical bounding boxes
            elif iou > 0.80:
                is_dup = True
                break

        if not is_dup:
            detections.append(det)

    return detections


def main():
    p = argparse.ArgumentParser(
        description="DetectLite Vision Transformer Object Detector"
    )

    p.add_argument("--image", required=True, help="Path to input image")
    p.add_argument(
        "--checkpoint",
        default="checkpoints/v4_224_07plus12_best.pt",
        help="Path to model checkpoint (.pt)"
    )
    p.add_argument(
        "--out",
        default="results/predictions/result.jpg",
        help="Path to save output visual result"
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence score threshold (default: 0.26 for clean, 0.15 for all/collages)"
    )
    p.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Inference resolution (default: 224 for clean, 320 for collages)"
    )
    p.add_argument(
        "--preset",
        choices=["clean", "all"],
        default="clean",
        help="'clean' (224px, 0.26 thresh) or 'all' (320px, 0.15 thresh for collages/small objects)"
    )

    args = p.parse_args()

    # Preset defaults
    if args.preset == "all":
        threshold = args.threshold if args.threshold is not None else 0.15
        image_size = args.image_size if args.image_size is not None else 320
    else:
        threshold = args.threshold if args.threshold is not None else 0.26
        image_size = args.image_size if args.image_size is not None else 224

    device = get_device()
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")

    model = MobileViTDetector(num_classes=20).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    weights = checkpoint.get("model_ema") or checkpoint.get("model", checkpoint)
    model.load_state_dict(weights)
    model.eval()

    original = Image.open(args.image).convert("RGB")
    original_width, original_height = original.size

    resized = original.resize((image_size, image_size), Image.BILINEAR)

    x = transforms.ToTensor()(resized)
    x = transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )(x).unsqueeze(0).to(device)

    # Warm-up
    with torch.no_grad():
        for _ in range(2):
            model(x)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(x)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    inference_time = (time.perf_counter() - start) * 1000

    boxes, scores, labels = decode_predictions(
        outputs,
        score_threshold=threshold,
        nms_iou=0.45,
        image_size=image_size
    )

    boxes = boxes[0].detach().cpu()
    scores = scores[0].detach().cpu()
    labels = labels[0].detach().cpu()

    # Scale coordinates back to original image size
    scale_x = original_width / float(image_size)
    scale_y = original_height / float(image_size)

    # Build raw detection list
    raw_detections = []
    for box, score, label in zip(boxes, scores, labels):
        x1 = max(0.0, min(float(box[0]) * scale_x, float(original_width)))
        y1 = max(0.0, min(float(box[1]) * scale_y, float(original_height)))
        x2 = max(0.0, min(float(box[2]) * scale_x, float(original_width)))
        y2 = max(0.0, min(float(box[3]) * scale_y, float(original_height)))
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        raw_detections.append({
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "score": float(score),
            "class": VOC_CLASSES[int(label)],
            "label": int(label),
            "area": w * h,
        })

    # Sort descending by confidence
    raw_detections.sort(key=lambda d: d["score"], reverse=True)

    # Deduplicate
    detections = deduplicate_detections(raw_detections)

    # Draw visual output
    draw = ImageDraw.Draw(original)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(14, int(original_width * 0.02)))
    except Exception:
        font = ImageFont.load_default()

    line_width = max(2, round(min(original_width, original_height) / 200))

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cls_name = det["class"]
        conf = det["score"]
        color = CLASS_COLORS.get(cls_name, (0, 200, 255))

        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        text = f"{cls_name} {conf * 100:.1f}%"
        text_box = draw.textbbox((0, 0), text, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        pad_x, pad_y = 6, 4
        lbl_w = text_w + pad_x * 2
        lbl_h = text_h + pad_y * 2

        lbl_x = max(0, min(x1, original_width - lbl_w))
        lbl_y = y1 - lbl_h - 2
        if lbl_y < 0:
            lbl_y = y1 + 2

        draw.rounded_rectangle(
            (lbl_x, lbl_y, lbl_x + lbl_w, lbl_y + lbl_h),
            radius=4,
            fill=color
        )
        draw.text(
            (lbl_x + pad_x, lbl_y + pad_y - 1),
            text,
            fill="white",
            font=font
        )

    # Save output
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    original.save(args.out, quality=95)

    print()
    print(f"==================================================")
    print(f"DetectLite Detections: {len(detections)} objects found")
    print(f"Preset: {args.preset.upper()} (resolution: {image_size}x{image_size}, threshold: {threshold})")
    print(f"Inference latency: {inference_time:.2f} ms ({1000.0/max(inference_time,0.1):.1f} FPS)")
    print(f"==================================================")
    for det in detections:
        b = det["box"]
        print(f"  [{det['class']:<11}] {det['score']*100:5.1f}%  box: [{b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}, {b[3]:.1f}]")
    print()
    print(f"Visual result saved to: {args.out}")


if __name__ == "__main__":
    main()
