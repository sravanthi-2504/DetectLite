"""
Box-correct, self-tested augmentation pipeline.

VOCDataset currently does its own inline random-resized-crop / hflip /
color-jitter. That's fine, but it means any coordinate bug in that logic
only shows up as a training-time mAP regression, hours later (this is what
happened in Exp2). This module pulls the same kind of augmentation out into
a standalone, unit-testable piece: every transform operates on the
*original*-resolution PIL image plus (boxes, labels), and `__main__` below
runs hundreds of randomized trials asserting the boxes stay valid after
every single step. Run it directly before training:

    python -m data.transforms

If it ever fails, stop and fix the transform before touching training --
that's a coordinate bug, not a training issue.

Usage from a dataset:

    from data.transforms import build_train_transforms
    transform = build_train_transforms(image_size=320)
    image, boxes, labels = transform(image, boxes, labels)   # boxes: (N, 4) xyxy float tensor, original image coords in/out until the final resize
"""

import random

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF


def _assert_valid_boxes(boxes, w, h, where):
    if boxes.numel() == 0:
        return
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    assert torch.all(x2 > x1), f"[{where}] found x2 <= x1"
    assert torch.all(y2 > y1), f"[{where}] found y2 <= y1"
    assert torch.all(x1 >= -1e-3), f"[{where}] x1 < 0"
    assert torch.all(y1 >= -1e-3), f"[{where}] y1 < 0"
    assert torch.all(x2 <= w + 1e-3), f"[{where}] x2 > width ({w})"
    assert torch.all(y2 <= h + 1e-3), f"[{where}] y2 > height ({h})"


class RandomResizedCropBox:
    """Crop a random sub-region; boxes outside the crop are dropped, boxes
    straddling the crop edge are clipped to it."""

    def __init__(self, scale=(0.7, 1.0), aspect=(0.8, 1.25), tries=10, min_box_size=4):
        self.scale = scale
        self.aspect = aspect
        self.tries = tries
        self.min_box_size = min_box_size

    def __call__(self, image, boxes, labels):
        w, h = image.size
        area = w * h

        for _ in range(self.tries):
            target_area = random.uniform(*self.scale) * area
            aspect = random.uniform(*self.aspect)
            crop_w = int(round((target_area * aspect) ** 0.5))
            crop_h = int(round((target_area / aspect) ** 0.5))
            if crop_w <= 0 or crop_h <= 0 or crop_w > w or crop_h > h:
                continue

            x0 = random.randint(0, w - crop_w)
            y0 = random.randint(0, h - crop_h)

            if boxes.numel() == 0:
                cropped = image.crop((x0, y0, x0 + crop_w, y0 + crop_h))
                _assert_valid_boxes(boxes, crop_w, crop_h, "crop/empty")
                return cropped, boxes, labels

            new_boxes = boxes.clone()
            new_boxes[:, [0, 2]] = (new_boxes[:, [0, 2]] - x0).clamp(0, crop_w)
            new_boxes[:, [1, 3]] = (new_boxes[:, [1, 3]] - y0).clamp(0, crop_h)

            keep = (
                (new_boxes[:, 2] - new_boxes[:, 0] > self.min_box_size)
                & (new_boxes[:, 3] - new_boxes[:, 1] > self.min_box_size)
            )
            if keep.sum() == 0:
                continue

            cropped = image.crop((x0, y0, x0 + crop_w, y0 + crop_h))
            kept_boxes = new_boxes[keep]
            _assert_valid_boxes(kept_boxes, crop_w, crop_h, "crop")
            return cropped, kept_boxes, labels[keep]

        # Every attempt failed (e.g. only tiny boxes): skip cropping rather
        # than silently corrupting coordinates.
        return image, boxes, labels


class RandomHorizontalFlipBox:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, boxes, labels):
        if random.random() >= self.p:
            return image, boxes, labels

        w, h = image.size
        image = TF.hflip(image)

        if boxes.numel():
            boxes = boxes.clone()
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = w - x2
            boxes[:, 2] = w - x1

        _assert_valid_boxes(boxes, w, h, "hflip")
        return image, boxes, labels


class ColorJitterBox:
    """Photometric only -- boxes are untouched, but we still assert they
    weren't accidentally clobbered by a copy/paste bug elsewhere in the
    pipeline."""

    def __init__(self, brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05):
        self.jitter = T.ColorJitter(
            brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
        )

    def __call__(self, image, boxes, labels):
        w, h = image.size
        image = self.jitter(image)
        _assert_valid_boxes(boxes, w, h, "color_jitter")
        return image, boxes, labels


class ResizeBox:
    """Final resize to the training resolution. Always applied last,
    train or val."""

    def __init__(self, image_size):
        self.image_size = image_size

    def __call__(self, image, boxes, labels):
        w, h = image.size
        sx = self.image_size / w
        sy = self.image_size / h
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        if boxes.numel():
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
        _assert_valid_boxes(boxes, self.image_size, self.image_size, "resize")
        return image, boxes, labels


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, boxes, labels):
        for t in self.transforms:
            image, boxes, labels = t(image, boxes, labels)
        return image, boxes, labels


def build_train_transforms(image_size=320):
    """Random-resized-crop -> hflip -> color jitter -> resize to
    `image_size`. Operates on the original-resolution PIL image; the
    caller still applies ToTensor()/Normalize() itself."""
    return Compose(
        [
            RandomResizedCropBox(),
            RandomHorizontalFlipBox(),
            ColorJitterBox(),
            ResizeBox(image_size),
        ]
    )


def build_val_transforms(image_size=320):
    """Deterministic: resize only, no augmentation."""
    return Compose([ResizeBox(image_size)])


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _random_synthetic_sample(max_boxes=5):
    w = random.randint(80, 500)
    h = random.randint(80, 500)
    image = Image.new("RGB", (w, h), color=(128, 128, 128))

    n = random.randint(0, max_boxes)
    boxes = []
    for _ in range(n):
        x1 = random.uniform(0, w - 5)
        y1 = random.uniform(0, h - 5)
        x2 = random.uniform(x1 + 1, w)
        y2 = random.uniform(y1 + 1, h)
        boxes.append([x1, y1, x2, y2])

    boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    labels = torch.randint(0, 20, (n,), dtype=torch.long)
    return image, boxes, labels


def _self_test(trials=500, image_size=320):
    transform = build_train_transforms(image_size=image_size)
    failures = 0

    for i in range(trials):
        image, boxes, labels = _random_synthetic_sample()
        n_in = boxes.shape[0]
        try:
            out_image, out_boxes, out_labels = transform(image, boxes, labels)
            assert out_image.size == (image_size, image_size), "output image is wrong size"
            assert out_boxes.shape[0] == out_labels.shape[0], "boxes/labels count mismatch"
            assert out_boxes.shape[0] <= n_in, "transform invented boxes"
            _assert_valid_boxes(out_boxes, image_size, image_size, "final")
        except AssertionError as e:
            failures += 1
            print(f"  trial {i}: FAIL -- {e}")

    print()
    if failures == 0:
        print(f"data.transforms self-test: OK ({trials} trials, image_size={image_size})")
    else:
        print(f"data.transforms self-test: FAILED ({failures}/{trials} trials)")
        raise SystemExit(1)


if __name__ == "__main__":
    _self_test()
