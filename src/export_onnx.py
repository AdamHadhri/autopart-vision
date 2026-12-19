"""Edge & Mobile Optimization: ONNX / FP16 export and latency benchmarking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from src.dataset import IMG_SIZE
from src.model import AutoPartMultiTaskNet, AutoPartONNXWrapper


def benchmark_pytorch(
    model: AutoPartMultiTaskNet,
    device: torch.device,
    use_fp16: bool = False,
    runs: int = 30,
    warmup: int = 5,
) -> float:
    """Return mean single-image inference latency in milliseconds."""
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    if use_fp16 and device.type == "cuda":
        model = model.half()
        dummy = dummy.half()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

    return float(((t1 - t0) / runs) * 1000.0)


def export_and_benchmark(
    checkpoint_path: str | Path = "checkpoints/autopart_efficientnet_b2.pth",
    onnx_path: str | Path = "checkpoints/autopart_efficientnet_b2.onnx",
) -> Dict[str, object]:
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        heads = ckpt.get("active_heads")
        model = AutoPartMultiTaskNet(pretrained=False, active_heads=heads)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = AutoPartMultiTaskNet(pretrained=False)

    results: Dict[str, object] = {}
    results["pytorch_cpu_fp32_ms"] = round(benchmark_pytorch(model, torch.device("cpu"), use_fp16=False), 2)

    if torch.cuda.is_available():
        results["pytorch_cuda_fp32_ms"] = round(benchmark_pytorch(model, torch.device("cuda"), use_fp16=False), 2)
        results["pytorch_cuda_fp16_ms"] = round(benchmark_pytorch(model, torch.device("cuda"), use_fp16=True), 2)

    onnx_out = Path(onnx_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = AutoPartONNXWrapper(model.cpu().float()).eval()
    dummy_cpu = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    try:
        torch.onnx.export(
            wrapper,
            dummy_cpu,
            str(onnx_out),
            input_names=["image"],
            output_names=list(wrapper.head_names) + ["feat_map"],
            dynamic_axes={"image": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        # Save linear head weights for pure-NumPy CAM heatmaps in ONNX Runtime
        head_weights = {
            name: model.heads[name][1].weight.detach().cpu().numpy().astype(np.float32)
            for name in wrapper.head_names
        }
        weights_path = onnx_out.with_name("head_weights.npz")
        np.savez_compressed(weights_path, **head_weights)
        results["head_weights_path"] = str(weights_path)
        results["onnx_path"] = str(onnx_out)
        results["onnx_size_mb"] = round(onnx_out.stat().st_size / (1024 * 1024), 2)

        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        arr = dummy_cpu.numpy().astype(np.float32)
        for _ in range(5):
            sess.run(None, {inp_name: arr})
        t0 = time.perf_counter()
        for _ in range(30):
            sess.run(None, {inp_name: arr})
        t1 = time.perf_counter()
        results["onnxruntime_cpu_ms"] = round(((t1 - t0) / 30) * 1000.0, 2)
    except Exception as exc:
        results["onnx_export_status"] = f"Skipped/Unavailable ({exc})"

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AutoPart-Vision to ONNX and benchmark latency")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/autopart_efficientnet_b2.pth")
    parser.add_argument("--onnx", type=str, default="checkpoints/autopart_efficientnet_b2.onnx")
    args = parser.parse_args()
    res = export_and_benchmark(args.checkpoint, args.onnx)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
