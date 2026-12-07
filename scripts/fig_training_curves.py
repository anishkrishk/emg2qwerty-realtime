"""Training curves: training-time validation CER (4 s windows) per epoch, seed-1501 run of each model.

Same encoding as the LM slope chart: color = encoder family, dashed = bidirectional.
Reads results_curves.json (from scripts/dump_curves.py) and writes
paper/figures/fig_training_curves.{png,pdf}.

Usage (from the repo root): python scripts/fig_training_curves.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
DASH = (0, (3.5, 2))
# (run, label, color, causal), in legend order
SERIES = [
    ("R11", "Bidir. GRU", YELLOW, False),
    ("R13", "Bidir. hybrid", ORANGE, False),
    ("R14", "Bidir. Transformer", AQUA, False),
    ("R24", "Causal hybrid", ORANGE, True),
    ("R01", "TDS baseline", BLUE, True),
    ("R21", "Causal Transformer", AQUA, True),
    ("R15", "Forward GRU (4.5M)", YELLOW, True),
]


def main() -> None:
    curves = json.loads((REPO / "results_curves.json").read_text())
    fig, ax = plt.subplots(figsize=(3.0, 2.45))
    handles = []
    for run, label, color, causal in SERIES:
        v = curves[run]["val/CER"]
        ax.plot(range(1, len(v) + 1), v, color=color, lw=1.3, ls="-" if causal else DASH,
                zorder=3 if causal else 2)
        handles.append(Line2D([], [], color=color, lw=1.4, ls="-" if causal else DASH, label=label))
    ax.set_xlim(0, 152)
    ax.set_ylim(10, 60)  # warmup epochs (CER above 60%) are off-scale
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6.3, handlelength=2.2,
              labelspacing=0.25, borderaxespad=0.1)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.17)
    out = REPO / "paper" / "figures" / "fig_training_curves"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", dpi=300)
    fig.savefig(f"{out}.pdf")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
