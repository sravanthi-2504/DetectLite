"""
train_v2.py -- builds on training/train.py (which already has cosine LR +
warmup + val-driven best-checkpoint + resume + backbone freeze/unfreeze).

What's new here:
  - --image-size, default 320 instead of 224 (resolution-limited small
    objects -- bottle/chair/pottedplant -- are exactly what this fixes)
  - EMA of model weights (usually the single cheapest mAP win available)
  - Gradient clipping (guards against the occasional exploding step once
    you're training at a higher resolution / with GIoU-dominated loss)
  - Uses models.losses_fcos.detection_loss (proper FCOS assignment +
    center sampling) instead of models.losses.detection_loss
  - Model selection and "best" checkpointing use mAP@0.50:0.95, not just
    mAP@0.50, since that's what actually reflects box quality (GIoU loss
    should move this metric more than mAP@0.50 alone)

Recommended run order (isolates variables):

  # 1. Loss change only, keep 224px, to confirm the loss function itself
  #    is a net positive before adding anything else.
  python -m training.train_v2 --data <voc_root> --image-size 224 \
      --epochs 15 --warmup-epochs 2 --patience 6 \
      --out checkpoints/v2_loss_only.pt --best-out checkpoints/v2_loss_only_best.pt

  # 2. Add the resolution bump once (1) beats your current best.
  python -m training.train_v2 --data <voc_root> --image-size 320 \
      --epochs 25 --warmup-epochs 2 --patience 8 \
      --out checkpoints/v2_320.pt --best-out checkpoints/v2_320_best.pt
"""

import argparse
import copy
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from data import VOCDataset, collate_fn
from models.detector import MobileViTDetector
from models.losses_fcos import detection_loss
from utils.boxes import decode_predictions


# ---------------------------------------------------------------------------
# LR schedule (identical to training/train.py)
# ---------------------------------------------------------------------------
def build_lr_lambda(total_epochs, warmup_epochs, min_lr_ratio=0.01):
    def lr_lambda(epoch):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine
    return lr_lambda


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------
class ModelEMA:
    """Exponential moving average of model weights. Track this alongside
    the raw model and validate/checkpoint whichever scores higher -- EMA
    usually wins once training has run more than a handful of epochs."""

    def __init__(self, model, decay=0.9995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            new_v = msd[k].detach()
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + (1.0 - self.decay) * new_v)
            else:
                v.copy_(new_v)


# ---------------------------------------------------------------------------
# Multi-IoU mAP, computed from a single detection pass (mirrors
# evaluation/final_metrics.py's evaluate_at_iou, kept local so train_v2.py
# has no import-order dependency on the evaluation package during training)
# ---------------------------------------------------------------------------
def _iou_one_to_many(box, boxes):
    if boxes.numel() == 0:
        return torch.empty(0)
    lt = torch.maximum(box[:2], boxes[:, :2])
    rb = torch.minimum(box[2:], boxes[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    a = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return inter / (a + b - inter).clamp(min=1e-12)


def _ap_from_pr(rec, prec):
    mrec = torch.cat([torch.tensor([0.0]), rec, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), prec, torch.tensor([0.0])])
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = torch.maximum(mpre[i - 1], mpre[i])
    idx = torch.nonzero(mrec[1:] != mrec[:-1]).flatten() + 1
    return float(torch.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))


def _map_at_iou(detections, gt, iou_threshold, num_classes=20):
    aps = []
    for cls in range(num_classes):
        n_gt = sum(len(v) for v in gt[cls].values())
        if n_gt == 0:
            continue
        preds = sorted(detections[cls], key=lambda x: x[0], reverse=True)
        matched = {k: torch.zeros(len(v), dtype=torch.bool) for k, v in gt[cls].items()}
        tp = torch.zeros(len(preds))
        fp = torch.zeros(len(preds))
        for j, (_, pb, image_id) in enumerate(preds):
            g = (
                torch.stack(gt[cls][image_id])
                if gt[cls].get(image_id)
                else torch.empty((0, 4))
            )
            if len(g) == 0:
                fp[j] = 1
                continue
            ious = _iou_one_to_many(pb, g)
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
            aps.append(_ap_from_pr(rec, prec))
        else:
            aps.append(0.0)
    return sum(aps) / max(len(aps), 1)


@torch.no_grad()
def compute_map_range(model, loader, device, iou_thresholds=(0.5, 0.6, 0.7, 0.8, 0.9),
                       score_threshold=0.05, num_classes=20, image_size=None):
    """One detection pass over `loader`, mAP reported at every IoU in
    `iou_thresholds`. Returns (map_at_first_threshold, map_averaged)."""
    was_training = model.training
    model.eval()

    detections = defaultdict(list)
    gt = defaultdict(lambda: defaultdict(list))

    for images, targets in loader:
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

    values = [
        _map_at_iou(detections, gt, iou, num_classes=num_classes) for iou in iou_thresholds
    ]

    if was_training:
        model.train()

    return values[0], sum(values) / len(values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="VOC root directory (used for both train and --val-split)")
    p.add_argument("--extra-train-data", nargs="*", default=[],
                    help="Additional 'root:split' pairs concatenated into the TRAINING set only "
                         "(e.g. datasets/VOCdevkit/VOC2007:trainval for the standard 07+12 protocol). "
                         "--val-split is always read from --data, never from these, so validation "
                         "stays on the same held-out set your earlier checkpoints were scored on.")
    p.add_argument("--image-size", type=int, default=320)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out", default="checkpoints/v2_last.pt")
    p.add_argument("--best-out", default=None,
                    help="Defaults to <out>_best<suffix> if not given")

    p.add_argument("--val-split", default="val")
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--val-iou-thresholds", type=float, nargs="+",
                    default=[0.5, 0.6, 0.7, 0.8, 0.9],
                    help="mAP is checkpointed on the average across these IoUs "
                         "(mAP@0.50:0.95-style, coarser step for speed)")

    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)

    p.add_argument("--pretrained-backbone", action="store_true", default=True)
    p.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false")
    p.add_argument("--drop-rate", type=float, default=0.1)
    p.add_argument("--drop-path-rate", type=float, default=0.1)
    p.add_argument("--freeze-backbone-epochs", type=int, default=0)

    p.add_argument("--box-weight", type=float, default=2.0,
                    help="Passed to models.losses_fcos.detection_loss")
    p.add_argument("--box-loss-type", choices=["giou", "ciou", "diou"], default="giou",
                    help="Box regression loss formulation (default: giou)")
    p.add_argument("--grad-clip", type=float, default=5.0,
                    help="Max grad norm; 0 disables clipping")
    p.add_argument("--ema-decay", type=float, default=0.9995,
                    help="0 disables EMA")
    p.add_argument("--neck", choices=["fpn", "bifpn", "pafpn", "p2_bifpn"], default="fpn",
                    help="Neck architecture: fpn (baseline), bifpn, pafpn, or p2_bifpn")
    p.add_argument("--head-type", choices=["unshared", "shared"], default="unshared",
                    help="Head architecture: unshared (baseline) or shared (efficient)")
    p.add_argument("--neck-channels", type=int, default=96,
                    help="Neck/head feature channels (default: 96)")
    p.add_argument("--use-dw-head", action="store_true", default=False,
                    help="Use depthwise-separable convs in head")
    p.add_argument("--init-from", default=None,
                    help="Path to checkpoint to initialize model weights from (e.g. for warm-starting higher resolution)")
    p.add_argument("--resume", default=None,
                    help="Path to checkpoint to resume full training state (model, EMA, optimizer, epoch) from")

    args = p.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    train_datasets = [VOCDataset(args.data, split="train", image_size=args.image_size, augment=True)]
    print(f"Train images from {args.data} (train): {len(train_datasets[0])}")

    for pair in args.extra_train_data:
        if ":" not in pair:
            raise ValueError(f"--extra-train-data entries must be 'root:split', got: {pair!r}")
        extra_root, extra_split = pair.rsplit(":", 1)
        extra_ds = VOCDataset(extra_root, split=extra_split, image_size=args.image_size, augment=True)
        print(f"Train images from {extra_root} ({extra_split}): {len(extra_ds)}")
        train_datasets.append(extra_ds)

    train_ds = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    print(f"Total training images: {len(train_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
    )

    val_loader = None
    if args.val_split:
        val_ds = VOCDataset(args.data, split=args.val_split, image_size=args.image_size, augment=False)
        val_loader = DataLoader(
            val_ds, batch_size=max(args.batch_size * 2, 8), shuffle=False,
            num_workers=args.workers, collate_fn=collate_fn,
        )

    model = MobileViTDetector(
        num_classes=20,
        pretrained_backbone=args.pretrained_backbone,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
        neck=args.neck,
        head_type=args.head_type,
        neck_channels=args.neck_channels,
        use_dw_head=args.use_dw_head,
    ).to(device)

    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device)
        weights = init_ckpt.get("model_ema") if (isinstance(init_ckpt, dict) and init_ckpt.get("model_ema") is not None) else (init_ckpt.get("model", init_ckpt) if isinstance(init_ckpt, dict) else init_ckpt)
        model.load_state_dict(weights)
        print(f"Initialized model weights from: {args.init_from}")

    if args.freeze_backbone_epochs > 0:
        model.freeze_backbone()
        print(f"Backbone frozen for the first {args.freeze_backbone_epochs} epoch(s).")

    ema_wrapper = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(args.epochs, args.warmup_epochs, args.min_lr_ratio)
    )

    out_path = Path(args.out)
    best_path = Path(args.best_out) if args.best_out else out_path.with_name(
        out_path.stem + "_best" + out_path.suffix
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_map = -1.0
    epochs_since_improve = 0
    start_epoch = 0

    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(resume_ckpt["model"])
        if ema_wrapper is not None and resume_ckpt.get("model_ema") is not None:
            ema_wrapper.ema.load_state_dict(resume_ckpt["model_ema"])
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_epoch = int(resume_ckpt.get("epoch", 0))
        if "val_map_range" in resume_ckpt and resume_ckpt["val_map_range"] is not None:
            best_map = float(resume_ckpt["val_map_range"])
        # Fast-forward scheduler
        for _ in range(start_epoch):
            scheduler.step()
        print(f"Resumed training from epoch {start_epoch} (best_map={best_map:.4f}) of {args.resume}")

    def save_checkpoint(path, epoch, val_map50, val_map_range):
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "model_ema": ema_wrapper.ema.state_dict() if ema_wrapper is not None else None,
            "optimizer": optimizer.state_dict(),
            "val_map50": val_map50,
            "val_map_range": val_map_range,
            "args": vars(args),
        }, path)

    log_csv_path = out_path.with_suffix(".csv")
    if not log_csv_path.exists() and start_epoch == 0:
        with open(log_csv_path, "w") as f:
            f.write("epoch,train_loss,val_map50,val_map_range,lr\n")

    for epoch in range(start_epoch, args.epochs):
        if args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs:
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=optimizer.param_groups[0]["lr"], weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, build_lr_lambda(args.epochs - epoch, 0, args.min_lr_ratio),
            )
            print(f"Backbone unfrozen at epoch {epoch + 1}.")

        model.train()
        running = 0.0

        bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, targets in bar:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = detection_loss(
                outputs, targets, image_size=args.image_size, box_weight=args.box_weight, box_loss_type=args.box_loss_type
            )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}: {float(loss.detach())}")

            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            if ema_wrapper is not None:
                ema_wrapper.update(model)

            running += float(loss.detach())
            bar.set_postfix(
                loss=f"{float(loss.detach()):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        scheduler.step()
        avg_train_loss = running / max(len(train_loader), 1)
        log_line = f"Epoch {epoch + 1}: train_loss={avg_train_loss:.5f}"

        run_val = val_loader is not None and (epoch + 1) % args.val_every == 0
        val_map50 = None
        val_map_range = None

        if run_val:
            eval_model = ema_wrapper.ema if ema_wrapper is not None else model
            val_map50, val_map_range = compute_map_range(
                eval_model, val_loader, device, iou_thresholds=args.val_iou_thresholds,
                image_size=args.image_size,
            )
            tag = "EMA" if ema_wrapper is not None else "raw"
            log_line += (
                f"  val_mAP@0.5={val_map50:.4f}"
                f"  val_mAP@{args.val_iou_thresholds[0]:.2f}:{args.val_iou_thresholds[-1]:.2f}={val_map_range:.4f}"
                f" ({tag})"
            )

        print(log_line)

        save_checkpoint(out_path, epoch + 1, val_map50, val_map_range)

        with open(log_csv_path, "a") as f:
            current_lr = optimizer.param_groups[0]["lr"]
            v50_str = f"{val_map50:.5f}" if val_map50 is not None else ""
            vr_str = f"{val_map_range:.5f}" if val_map_range is not None else ""
            f.write(f"{epoch + 1},{avg_train_loss:.5f},{v50_str},{vr_str},{current_lr:.6e}\n")

        if run_val:
            if val_map_range > best_map:
                best_map = val_map_range
                epochs_since_improve = 0
                save_checkpoint(best_path, epoch + 1, val_map50, val_map_range)
                print(f"  -> new best (val_mAP@0.50:0.90={best_map:.4f}), saved to {best_path}")
            else:
                epochs_since_improve += 1
                if args.patience > 0 and epochs_since_improve >= args.patience:
                    print(
                        f"No improvement for {epochs_since_improve} validations "
                        f"(patience={args.patience}). Stopping early at epoch {epoch + 1}."
                    )
                    break

    if val_loader is not None:
        print(f"Done. Best val mAP@0.50:0.90={best_map:.4f} -> {best_path}")
    else:
        print(f"Done. Last checkpoint -> {out_path} (no --val-split given, so no best checkpoint was tracked)")


if __name__ == "__main__":
    main()
