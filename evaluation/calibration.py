"""
Confidence calibration report: reliability diagram (as text bins) + ECE.

Your threshold sweep already showed *that* low-confidence detections are
mostly wrong (score=0.05 -> 12% precision). This script measures the same
failure directly as calibration, per confidence bin, and gives a single
Expected Calibration Error (ECE) number you can compare across checkpoints
-- e.g. baseline vs. after switching to models/losses_fcos.py.

A detection with score s is "correct" if it's a true positive at
--iou-threshold (same greedy one-to-one matching used everywhere else in
this repo). For each score bin, calibration means:

    average confidence in the bin  ~=  fraction correct in the bin

Usage:
    python -m evaluation.calibration \
        --data datasets/VOCdevkit/VOC2012 \
        --checkpoint checkpoints/your_checkpoint.pt \
        --split val
"""

import argparse
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import VOCDataset, collate_fn
from models.detector import MobileViTDetector
from utils.boxes import decode_predictions


def iou_one_to_many(box, boxes):
    if boxes.numel() == 0:
        return torch.empty(0)

    lt = torch.maximum(box[:2], boxes[:, :2])
    rb = torch.minimum(box[2:], boxes[:, 2:])
    wh = (rb - lt).clamp(min=0)

    inter = wh[:, 0] * wh[:, 1]

    a = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)

    return inter / (a + b - inter).clamp(min=1e-12)


def collect_scored_matches(model, loader, device, iou_threshold, score_threshold):
    """
    Run the model over `loader` and, for every kept detection, record
    (score, is_correct). Matching is greedy by descending score within
    each class/image, same rule voc_map.py and threshold_sweep.py use, so
    calibration numbers line up with the mAP/F1 numbers you already have.
    """
    detections = defaultdict(list)
    gt = defaultdict(lambda: defaultdict(list))

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Collecting detections"):
            images = images.to(device)
            outputs = model(images)
            boxes, scores, labels = decode_predictions(
                outputs, score_threshold=score_threshold
            )

            for i, target in enumerate(targets):
                image_id = target["image_id"]
                for box, label in zip(target["boxes"], target["labels"]):
                    gt[int(label)][image_id].append(box.cpu())
                for box, score, label in zip(boxes[i], scores[i], labels[i]):
                    detections[int(label)].append((float(score), box.cpu(), image_id))

    scored_matches = []  # (score, is_correct)

    for cls, preds in detections.items():
        preds = sorted(preds, key=lambda x: x[0], reverse=True)
        matched = {
            k: torch.zeros(len(v), dtype=torch.bool) for k, v in gt[cls].items()
        }

        for score, pred_box, image_id in preds:
            gt_boxes = (
                torch.stack(gt[cls][image_id])
                if gt[cls].get(image_id)
                else torch.empty((0, 4))
            )

            if len(gt_boxes) == 0:
                scored_matches.append((score, False))
                continue

            ious = iou_one_to_many(pred_box, gt_boxes)
            best, idx = ious.max(0)
            idx = int(idx)

            if float(best) >= iou_threshold and not matched[image_id][idx]:
                scored_matches.append((score, True))
                matched[image_id][idx] = True
            else:
                scored_matches.append((score, False))

    return scored_matches


def reliability_bins(scored_matches, num_bins=10):
    """
    Equal-width bins over [0, 1]. Returns a list of dicts with per-bin
    count, mean predicted confidence, and empirical precision, plus the
    overall (count-weighted) Expected Calibration Error.
    """
    bins = [
        {"lo": i / num_bins, "hi": (i + 1) / num_bins, "scores": [], "correct": []}
        for i in range(num_bins)
    ]

    for score, is_correct in scored_matches:
        idx = min(int(score * num_bins), num_bins - 1)
        bins[idx]["scores"].append(score)
        bins[idx]["correct"].append(1.0 if is_correct else 0.0)

    total = len(scored_matches)
    ece = 0.0
    rows = []

    for b in bins:
        n = len(b["scores"])
        if n == 0:
            rows.append(
                {"lo": b["lo"], "hi": b["hi"], "n": 0, "avg_conf": None, "precision": None}
            )
            continue

        avg_conf = sum(b["scores"]) / n
        precision = sum(b["correct"]) / n
        ece += (n / total) * abs(avg_conf - precision)

        rows.append(
            {"lo": b["lo"], "hi": b["hi"], "n": n, "avg_conf": avg_conf, "precision": precision}
        )

    return rows, ece


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--score-threshold", type=float, default=0.01,
                         help="Minimum score kept before binning; low so low-confidence bins are populated.")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    dataset = VOCDataset(args.data, split=args.split, image_size=args.image_size)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn
    )

    model = MobileViTDetector(num_classes=20).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])

    scored_matches = collect_scored_matches(
        model, loader, device, args.iou_threshold, args.score_threshold
    )

    rows, ece = reliability_bins(scored_matches, num_bins=args.num_bins)

    print()
    print("=" * 72)
    print("CONFIDENCE CALIBRATION")
    print("=" * 72)
    print(f"IoU threshold: {args.iou_threshold:.2f}   Score floor: {args.score_threshold:.2f}")
    print()
    print(f"{'Bin':>14} {'Count':>8} {'Avg conf':>10} {'Precision':>10} {'Gap':>8}")
    print("-" * 72)

    for row in rows:
        label = f"[{row['lo']:.2f},{row['hi']:.2f})"
        if row["n"] == 0:
            print(f"{label:>14} {0:>8}          -          -        -")
            continue
        gap = row["avg_conf"] - row["precision"]
        print(
            f"{label:>14} {row['n']:>8} {row['avg_conf']:>10.4f} "
            f"{row['precision']:>10.4f} {gap:>+8.4f}"
        )

    print("-" * 72)
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print()
    print(
        "A well-calibrated model has avg confidence ~= precision in every "
        "bin (Gap near 0). A large positive gap in the low-confidence bins "
        "means the model is over-confident about detections that are "
        "usually wrong -- exactly what the earlier threshold sweep flagged "
        "at score=0.05. Compare this ECE before/after a loss-function or "
        "training change to see whether calibration actually improved, "
        "independent of whether mAP moved."
    )


if __name__ == "__main__":
    main()
