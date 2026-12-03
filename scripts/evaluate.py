"""Evaluate finished runs on a full session (val by default; test once, at the end).

For each run in runs/<ID>/ this script:
  1. rebuilds the run's own validation transforms from its saved Hydra config,
  2. reloads its best checkpoint and computes emissions for the whole session in
     overlapping training-length windows (identical to one full pass for the
     causal conv baseline; --full gives the repo's single-pass test procedure),
  3. decodes greedily (and, with --beam, with beam search + the 6-gram char LM),
  4. reports CER and its breakdown (wrong / missed / extra characters), the most
     confused key pairs, and keystroke emission delay,
  5. writes runs/<ID>/eval_<split>.json and an aggregate results_<split>.csv.

Usage (from the repo root, with the venv active):
  python scripts/evaluate.py --runs all --split val
  python scripts/evaluate.py --runs R01 R11 R13 --split val --beam --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np
import torch
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf

from emg2qwerty import transforms as T
from emg2qwerty.data import EMGSessionData
from emg2qwerty.decoder import CTCBeamDecoder, CTCGreedyDecoder

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
LM_PATH = REPO / "models" / "lm" / "wikitext-103-6gram-charlm.bin"


def run_info(cfg) -> dict:
    """Experiment settings worth a column in the results table."""
    enc = cfg.module.get("encoder", None)
    encoder = enc["_target_"].split(".")[-1] if enc is not None else "TDSConvEncoder"
    if enc is None:
        causal = True  # unpadded, right-aligned convs: output t only sees the past
    elif "Transformer" in encoder:
        causal = bool(enc.get("causal", False))
    else:
        causal = not bool(enc.get("bidirectional", True))
    return {
        "encoder": encoder,
        "causal": causal,
        "seed": int(cfg.seed),
        "right_pad_ms": float(cfg.datamodule.padding[1]) / 2,  # 2 kHz samples -> ms
        "electrodes": int(cfg.get("electrode_subset", {}).get("num_kept", 16)),
        "sample_rate_hz": 2000 // int(cfg.get("downsample", {}).get("factor", 1)),
    }


def windowed_forward(model, inputs, device, window: int, left: int, right: int):
    """Run the model over a long input in overlapping windows about as long as the
    training windows (5 s = 622 frames), keeping each window's middle.

    Every kept output has at least `left` frames of past and `right` frames of
    future context inside its window. Causal convolutional models whose receptive
    field fits in `left` give exactly the same outputs as one full pass; RNN and
    Transformer state is reset every window, matching the conditions they were
    trained under. Returns emissions for input frames [t_diff, T) and t_diff.
    """
    T = inputs.shape[0]
    step = window - left - right
    pieces, t_diff, start = [], None, 0
    while start < T:
        lo, hi = max(start - left, 0), min(start + step + right, T)
        y = model(inputs[lo:hi].unsqueeze(1).to(device))[:, 0]
        if t_diff is None:
            t_diff = (hi - lo) - y.shape[0]
            assert t_diff <= left, f"left context {left} must cover receptive field {t_diff}"
        # Output j of this window belongs to input frame lo + t_diff + j.
        a, b = max(start, lo + t_diff), min(start + step, hi)
        if b > a:
            pieces.append(y[a - lo - t_diff : b - lo - t_diff])
        start += step
    return torch.cat(pieces), t_diff


@torch.no_grad()
def compute_emissions(run_dir: Path, cfg, split: str, device: str, args):
    """Best checkpoint -> log-prob emissions over the whole session.

    Returns emissions (T_out, num_classes), the time at which each output frame
    could be produced in a streaming setting, the ground-truth LabelData, and the
    parameter count.
    """
    ckpts = [p for p in sorted((run_dir / "checkpoints").glob("*.ckpt")) if p.name != "last.ckpt"]
    module = get_class(cfg.module._target_).load_from_checkpoint(str(ckpts[-1]), map_location=device)
    model = module.model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())

    val_transforms = OmegaConf.to_container(cfg.transforms.val, resolve=True)
    transform = T.Compose([instantiate(c) for c in val_transforms])

    session_name = cfg.dataset[split][0]["session"]
    with EMGSessionData(REPO / "data" / f"{session_name}.hdf5") as session:
        window = session[:]
        sample_times = window[EMGSessionData.TIMESTAMPS]
        target = session.ground_truth(sample_times[0], sample_times[-1])

    inputs = transform(window)  # (T_in, bands, electrodes, freq)
    if args.full:  # one pass over the whole session, like the repo's test step
        emissions = model(inputs.unsqueeze(1).to(device))[:, 0]  # (T_out, num_classes)
        t_diff = inputs.shape[0] - emissions.shape[0]
    else:
        emissions, t_diff = windowed_forward(model, inputs, device, args.window, args.left, args.right)

    # Output frame i of a right-aligned encoder depends on input frames <= i + t_diff.
    # It can be produced once the last raw sample of that spectrogram frame arrives.
    hop, n_fft = int(cfg.logspec.hop_length), int(cfg.logspec.n_fft)
    factor = int(cfg.get("downsample", {}).get("factor", 1))
    frames = np.arange(emissions.shape[0]) + t_diff
    sample_idx = np.minimum((frames * hop + n_fft - 1) * factor, len(window) - 1)
    out_times = sample_times[sample_idx]

    return emissions.float().cpu().numpy(), out_times, target, params


def analyze(pred_text: str, target_text: str) -> dict:
    """CER and its breakdown, from the edits that turn the prediction into the target."""
    ops = Levenshtein.editops(pred_text, target_text)
    counts = Counter(op for op, _, _ in ops)
    n = len(target_text)
    confusions = Counter(
        (target_text[j], pred_text[i]) for op, i, j in ops if op == "replace"
    )
    return {
        "cer": 100 * len(ops) / n,
        "wrong_rate": 100 * counts["replace"] / n,  # wrong character (repo: SER)
        "missed_rate": 100 * counts["insert"] / n,  # typed but never output (repo: IER)
        "extra_rate": 100 * counts["delete"] / n,  # output but never typed (repo: DER)
        "top_confusions": " ".join(f"{t}>{p}:{c}" for (t, p), c in confusions.most_common(10)),
        "target_chars": n,
    }


def emission_delays_ms(pred_text, pred_times, target_text, target_times) -> np.ndarray:
    """For every correctly decoded keystroke: emission time minus key-press time."""
    delays = []
    for op, i1, i2, j1, j2 in Levenshtein.opcodes(pred_text, target_text):
        if op == "equal":
            delays.extend(np.asarray(pred_times[i1:i2]) - np.asarray(target_times[j1:j2]))
    return 1000 * np.asarray(delays, dtype=float)


def beam_decode(job):
    """Beam search + 6-gram character LM (repo defaults). Runs in a worker process."""
    run_id, emissions, out_times = job
    start = time.time()
    decoder = CTCBeamDecoder(
        beam_size=50,
        max_labels_per_timestep=10,
        lm_path=str(LM_PATH),
        lm_weight=2.0,
        insertion_bonus=2.0,
        delete_key="Key.backspace",
    )
    pred = decoder.decode(emissions=emissions, timestamps=out_times, finish=True)
    return run_id, pred.text, time.time() - start


def finished_runs(requested: list[str]) -> list[str]:
    ids = (
        sorted(p.parent.parent.name for p in RUNS.glob("R*/hydra_configs/config.yaml"))
        if requested == ["all"]
        else requested
    )
    done = []
    for run_id in ids:
        log = RUNS / f"{run_id}.log"
        if log.exists() and "best_checkpoint" in log.read_text(errors="ignore"):
            done.append(run_id)
        else:
            print(f"{run_id}: not finished (or no log), skipping")
    return done


def write_csv(split: str) -> Path:
    rows = [json.loads(p.read_text()) for p in sorted(RUNS.glob(f"R*/eval_{split}.json"))]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    out = REPO / f"results_{split}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["all"], help="run IDs, or 'all'")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--beam", action="store_true", help="also decode with beam search + char LM (slow)")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes for beam search")
    parser.add_argument("--full", action="store_true", help="one pass over the whole session instead of windows")
    parser.add_argument("--window", type=int, default=622, help="window length in frames (training: 622)")
    parser.add_argument("--left", type=int, default=150, help="past context frames per window")
    parser.add_argument("--right", type=int, default=150, help="future context frames per window")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_mode = "full" if args.full else f"window{args.window}_l{args.left}_r{args.right}"

    results, targets, beam_jobs = {}, {}, []
    for run_id in finished_runs(args.runs):
        cfg = OmegaConf.load(RUNS / run_id / "hydra_configs" / "config.yaml")
        emissions, out_times, target, params = compute_emissions(RUNS / run_id, cfg, args.split, device, args)
        pred = CTCGreedyDecoder().decode(emissions=emissions, timestamps=out_times)
        delays = emission_delays_ms(pred.text, pred.timestamps, target.text, target.timestamps)
        res = {
            "run": run_id,
            "split": args.split,
            "eval_mode": eval_mode,
            "params_M": round(params / 1e6, 3),
            **run_info(cfg),
            **{f"greedy_{k}": v for k, v in analyze(pred.text, target.text).items()},
            # Delay is only meaningful for causal models; bidirectional ones also see the future.
            "delay_median_ms": float(np.median(delays)) if len(delays) else None,
            "delay_mean_ms": float(np.mean(delays)) if len(delays) else None,
            "delay_p90_ms": float(np.percentile(delays, 90)) if len(delays) else None,
            "delay_matched_chars": int(len(delays)),
        }
        results[run_id], targets[run_id] = res, target.text
        if args.beam:
            beam_jobs.append((run_id, emissions, out_times))
        delay = f"{res['delay_median_ms']:.0f} ms" if res["delay_median_ms"] is not None else "n/a"
        print(f"{run_id}: greedy CER {res['greedy_cer']:6.2f}   median delay {delay}   ({res['encoder']}, causal={res['causal']})")

    if beam_jobs:
        print(f"Beam search + LM on {len(beam_jobs)} runs with {args.workers} workers (this is slow)...")
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for run_id, text, secs in pool.imap_unordered(beam_decode, beam_jobs):
                stats = analyze(text, targets[run_id])
                results[run_id].update({f"beam_{k}": v for k, v in stats.items()})
                print(f"{run_id}: beam+LM CER {stats['cer']:6.2f}   ({secs / 60:.1f} min)")

    for run_id, res in results.items():
        path = RUNS / run_id / f"eval_{args.split}.json"
        merged = json.loads(path.read_text()) if path.exists() else {}
        merged.update(res)  # keep earlier beam results when re-running greedy only
        path.write_text(json.dumps(merged, indent=2))
    if results:
        print(f"Wrote {write_csv(args.split)}")


if __name__ == "__main__":
    main()