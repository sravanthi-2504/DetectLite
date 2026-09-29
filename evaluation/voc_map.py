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
    a = (box[2]-box[0]).clamp(min=0) * (box[3]-box[1]).clamp(min=0)
    b = (boxes[:,2]-boxes[:,0]).clamp(min=0) * (boxes[:,3]-boxes[:,1]).clamp(min=0)
    return inter / (a + b - inter).clamp(min=1e-12)

def ap_from_pr(rec, prec):
    mrec = torch.cat([torch.tensor([0.]), rec, torch.tensor([1.])])
    mpre = torch.cat([torch.tensor([0.]), prec, torch.tensor([0.])])
    for i in range(len(mpre)-1, 0, -1):
        mpre[i-1] = torch.maximum(mpre[i-1], mpre[i])
    idx = torch.nonzero(mrec[1:] != mrec[:-1]).flatten() + 1
    return float(torch.sum((mrec[idx]-mrec[idx-1]) * mpre[idx]))

@torch.no_grad()
def compute_map(
    model,
    loader,
    device,
    iou_threshold=0.5,
    score_threshold=0.05,
    num_classes=20,
    verbose=False,
    image_size=None,
):
    """
    Compute VOC-style mAP for a model on a given dataloader.

    Reusable entry point so training/train.py can call this for
    per-epoch validation, without duplicating the AP logic that
    lives in this file's CLI.

    Returns:
        mAP (float), per_class_ap (dict[int, float])
    """
    was_training = model.training
    model.eval()

    detections = defaultdict(list)
    gt = defaultdict(lambda: defaultdict(list))

    iterator = tqdm(loader, desc="Validating", leave=False) if verbose else loader
    for images, targets in iterator:
        images = images.to(device)
        outputs = model(images)
        boxes, scores, labels = decode_predictions(
            outputs, score_threshold=score_threshold, image_size=image_size
        )
        for i, t in enumerate(targets):
            image_id = t["image_id"]
            for b, l in zip(t["boxes"], t["labels"]):
                gt[int(l)][image_id].append(b.cpu())
            for b, s, l in zip(boxes[i], scores[i], labels[i]):
                detections[int(l)].append((float(s), b.cpu(), image_id))

    per_class_ap = {}
    for cls in range(num_classes):
        n_gt = sum(len(v) for v in gt[cls].values())
        if n_gt == 0:
            continue
        preds = sorted(detections[cls], key=lambda x: x[0], reverse=True)
        matched = {k: torch.zeros(len(v), dtype=torch.bool) for k, v in gt[cls].items()}
        tp = torch.zeros(len(preds))
        fp = torch.zeros(len(preds))

        for j, (_, pb, image_id) in enumerate(preds):
            g = torch.stack(gt[cls].get(image_id, [])) if gt[cls].get(image_id) else torch.empty((0, 4))
            if len(g) == 0:
                fp[j] = 1
                continue
            ious = iou_one_to_many(pb, g)
            best, idx = ious.max(0)
            idx = int(idx)
            if float(best) >= iou_threshold and not matched[image_id][idx]:
                tp[j] = 1
                matched[image_id][idx] = True
            else:
                fp[j] = 1

        if len(preds):
            tc, fc = torch.cumsum(tp, 0), torch.cumsum(fp, 0)
            rec = tc / n_gt
            prec = tc / (tc + fc).clamp(min=1e-12)
            ap = ap_from_pr(rec, prec)
        else:
            ap = 0.0
        per_class_ap[cls] = ap
        if verbose:
            print(f"class {cls:2d}: AP={ap:.4f}")

    mAP = sum(per_class_ap.values()) / max(len(per_class_ap), 1)

    if was_training:
        model.train()

    return mAP, per_class_ap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--score-threshold", type=float, default=0.05)
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--image-size", type=int, default=None,
                   help="Image resolution for evaluation. If not specified, inferred from checkpoint args or defaults to 224.")
    p.add_argument("--use-ema", action="store_true", default=True,
                   help="Use EMA weights from checkpoint if available (default: True)")
    p.add_argument("--no-ema", dest="use_ema", action="store_false",
                   help="Force using raw (non-EMA) model weights")
    args = p.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)

    # Resolve image size
    image_size = args.image_size
    if image_size is None:
        image_size = ckpt.get("args", {}).get("image_size", 224) if isinstance(ckpt, dict) else 224
    print(f"Evaluation image size: {image_size}x{image_size}")

    ds = VOCDataset(args.data, split=args.split, image_size=image_size)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)

    model_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    neck = model_args.get("neck", "fpn")
    head_type = model_args.get("head_type", "unshared")
    neck_channels = model_args.get("neck_channels", 96)
    use_dw_head = model_args.get("use_dw_head", False)

    model = MobileViTDetector(
        num_classes=20,
        neck=neck,
        head_type=head_type,
        neck_channels=neck_channels,
        use_dw_head=use_dw_head,
    ).to(device).eval()

    if args.use_ema and isinstance(ckpt, dict) and ckpt.get("model_ema") is not None:
        print("Loading Model EMA weights from checkpoint.")
        model.load_state_dict(ckpt["model_ema"])
    else:
        print("Loading raw model weights from checkpoint.")
        state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
        model.load_state_dict(state)

    mAP, per_class = compute_map(
        model, loader, device,
        iou_threshold=args.iou_threshold,
        score_threshold=args.score_threshold,
        verbose=True,
        image_size=image_size,
    )
    print(f"mAP@{args.iou_threshold:.2f}: {mAP:.4f}")

if __name__ == "__main__":
    main()
