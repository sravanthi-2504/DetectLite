import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader
from data import VOCDataset, collate_fn

def bench(workers):
    ds = VOCDataset("datasets/VOCdevkit/VOC2012", split="train", image_size=320, augment=True)
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=workers, collate_fn=collate_fn)
    
    t0 = time.perf_counter()
    count = 0
    for images, targets in loader:
        count += 1
        if count >= 30:
            break
    elapsed = time.perf_counter() - t0
    it_per_sec = count / elapsed
    print(f"num_workers={workers}: {it_per_sec:.2f} it/s ({count} batches in {elapsed:.2f}s)")
    return it_per_sec

if __name__ == "__main__":
    bench(0)
    bench(2)
    bench(4)
