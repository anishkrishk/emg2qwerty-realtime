"""CPU cost of the causal models for streaming, on a single core.

For each run, reports:
  - MFLOPs per output frame when the whole sequence is processed at once: the
    compute a stateful streaming implementation would pay per 8 ms frame;
  - amortized ms per frame for that batched-over-time computation (a lower bound
    on per-frame latency);
  - naive streaming latency: every 8 ms, recompute the model on the most recent
    `context` frames and keep the last output (median and p99 ms per hop; an upper
    bound that a stateful engine avoids).
A frame arrives every 8 ms, so a model is real-time on one core when its
per-frame time is below 8 ms.

Run on a quiet machine (no training or decoding in the background):
  python scripts/benchmark_cpu.py                 # R01 R24 R21 R15
  python scripts/benchmark_cpu.py --runs R01 R24
Writes results_cpu.csv and paper/tables/cpu_cost.tex.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import get_class
from omegaconf import OmegaConf
from torch.utils.flop_counter import FlopCounterMode

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
NAMES = {
    "R01": "TDS conv (baseline)",
    "R24": "Causal CNN+GRU hybrid",
    "R21": "Causal Transformer",
    "R15": "Forward GRU (4.5M)",
}
FRAME_MS = 8.0  # one spectrogram frame every 8 ms (125 Hz)


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def load_model(run_id: str):
    cfg = OmegaConf.load(RUNS / run_id / "hydra_configs" / "config.yaml")
    ckpts = [p for p in sorted((RUNS / run_id / "checkpoints").glob("*.ckpt")) if p.name != "last.ckpt"]
    module = get_class(cfg.module._target_).load_from_checkpoint(str(ckpts[-1]), map_location="cpu")
    bins = int(cfg.logspec.n_fft) // 2 + 1
    model = module.model.eval()
    return model, bins, sum(p.numel() for p in model.parameters())


def make_input(frames: int, bins: int) -> torch.Tensor:
    return torch.randn(frames, 1, 2, 16, bins)  # (T, N, bands, electrodes, freq)


@torch.no_grad()
def sequence_reduction(model, bins: int) -> int:
    """Frames lost by unpadded convolutions (124 for TDS, 62 for the hybrid, else 0)."""
    return 300 - model(make_input(300, bins)).shape[0]


def flops_per_frame(model, bins: int, delta: int, frames: int) -> float:
    model.train()  # disables fused inference fast paths so every matmul is counted
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(make_input(frames + delta, bins))
    model.eval()
    return counter.get_total_flops() / frames


@torch.no_grad()
def amortized_ms(model, bins: int, delta: int, frames: int, reps: int = 5) -> float:
    x = make_input(frames + delta, bins)
    model(x)  # warm-up
    start = time.perf_counter()
    for _ in range(reps):
        model(x)
    return (time.perf_counter() - start) / reps / frames * 1000


@torch.no_grad()
def naive_hop_ms(model, bins: int, context: int, hops: int = 300, warmup: int = 30) -> np.ndarray:
    x = make_input(context, bins)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(hops):
        start = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - start)
    return np.asarray(times) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(NAMES))
    parser.add_argument("--frames", type=int, default=600, help="sequence length for FLOPs / amortized timing")
    parser.add_argument("--context", type=int, default=150, help="naive-streaming context (frames) for non-TDS models")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cpu = cpu_name()
    print(f"CPU: {cpu} | threads: {torch.get_num_threads()} | torch {torch.__version__}")

    rows = []
    for run_id in args.runs:
        model, bins, params = load_model(run_id)
        delta = sequence_reduction(model, bins)
        # TDS: exactly its receptive field (identical outputs). Others: bounded memory.
        context = delta + 1 if delta >= 124 else max(delta + 1, args.context)
        flops = flops_per_frame(model, bins, delta, args.frames)
        amort = amortized_ms(model, bins, delta, args.frames)
        hops = naive_hop_ms(model, bins, context)
        row = {
            "run": run_id,
            "model": NAMES.get(run_id, run_id),
            "params_M": round(params / 1e6, 2),
            "mflops_per_frame": round(flops / 1e6, 2),
            "two_x_params_mflops": round(2 * params / 1e6, 2),  # sanity reference
            "amortized_ms_per_frame": round(amort, 3),
            "naive_context_frames": context,
            "naive_ms_per_hop_median": round(float(np.median(hops)), 2),
            "naive_ms_per_hop_p99": round(float(np.percentile(hops, 99)), 2),
            "cpu": cpu,
        }
        rows.append(row)
        print(
            f"{run_id} {row['model']:<24} {row['params_M']:>5}M  {row['mflops_per_frame']:>7} MFLOPs/frame "
            f"(2x params: {row['two_x_params_mflops']})  amortized {row['amortized_ms_per_frame']:.3f} ms/frame  "
            f"naive {row['naive_ms_per_hop_median']} ms/hop (p99 {row['naive_ms_per_hop_p99']}, {context} frames)"
        )

    with (REPO / "results_cpu.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    table = [
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Model & Params & MFLOPs & Amortized & Naive streaming \\",
        r" & (M) & / frame & ms / frame & ms / hop (p99) \\", r"\midrule",
    ]
    for r in rows:
        table.append(
            f"{r['model']} & {r['params_M']:.1f} & {r['mflops_per_frame']:.1f} & "
            f"{r['amortized_ms_per_frame']:.2f} & {r['naive_ms_per_hop_median']:.1f} ({r['naive_ms_per_hop_p99']:.1f}) \\\\"
        )
    table += [r"\bottomrule", r"\end{tabular}"]
    out = REPO / "paper" / "tables" / "cpu_cost.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(table) + "\n")
    print(f"Wrote results_cpu.csv and {out.relative_to(REPO)}  (budget: {FRAME_MS:.0f} ms per frame)")


if __name__ == "__main__":
    main()