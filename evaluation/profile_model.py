import time
import torch
from models.detector import MobileViTDetector


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = MobileViTDetector(num_classes=20).to(device).eval()

    # Load the best trained checkpoint if available.
    checkpoint = torch.load(
        "checkpoints/v2_loss_only_best.pt",
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_ema"])

    image_size = 224
    x = torch.randn(1, 3, image_size, image_size, device=device)

    print("Device:", device)
    print("Input:", f"{image_size}x{image_size}")

    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,} ({params/1e6:.3f} M)")

    # FLOPs
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, x).total()
        print(f"FLOPs: {flops:,} ({flops/1e9:.3f} GFLOPs)")
    except Exception as e:
        print("FLOP profiling unavailable:", type(e).__name__, e)

    # Warm-up
    warmup = 10
    iterations = 50

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)

    if device.type == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(iterations):
            _ = model(x)

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    latency_ms = (elapsed / iterations) * 1000
    fps = 1000 / latency_ms

    print()
    print("=" * 50)
    print("INFERENCE BENCHMARK")
    print("=" * 50)
    print(f"Warm-up iterations : {warmup}")
    print(f"Measured iterations: {iterations}")
    print(f"Latency            : {latency_ms:.2f} ms/image")
    print(f"FPS                : {fps:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
