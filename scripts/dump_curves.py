"""Extract per-epoch training-time validation and training CER from each run's TensorBoard logs.

Reads runs/<ID>/lightning_logs/*/events.out.tfevents.* (the training run's file is the one with
150 val/CER points) and writes results_curves.json: {run: {"val/CER": [...], "train/CER": [...]}}.
The lightning_logs folders are not in git; they are in the run backup.

Usage (from the repo root): python scripts/dump_curves.py
"""

from __future__ import annotations

import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path(__file__).resolve().parents[1]
TAGS = ("val/CER", "train/CER")


def main() -> None:
    curves = {}
    for run_dir in sorted((REPO / "runs").glob("R*")):
        for f in run_dir.glob("lightning_logs/*/events.out.tfevents.*"):
            ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
            ea.Reload()
            if "val/CER" in ea.Tags()["scalars"] and len(ea.Scalars("val/CER")) > 1:
                curves[run_dir.name] = {t: [round(e.value, 3) for e in ea.Scalars(t)] for t in TAGS}
    out = REPO / "results_curves.json"
    out.write_text(json.dumps(curves, separators=(",", ":")))
    print(f"Wrote {out} ({len(curves)} runs)")


if __name__ == "__main__":
    main()
