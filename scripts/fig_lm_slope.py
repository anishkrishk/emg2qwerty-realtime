"""Slope chart: test CER with greedy decoding vs. beam search + character LM, one line per model.

Reads the per-run greedy_cer and beam_cer columns of results_test.csv (scripts/evaluate.py --beam)
and plots the mean over seeds. Color = encoder family (same as the other figures); line style =
causal (solid) vs. bidirectional (dashed); every line is direct-labeled.
Writes paper/figures/fig_lm_slope.{png,pdf}.

Usage (from the repo root): python scripts/fig_lm_slope.py
"""
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
})

# (label, family color, causal, seed runs)
MODELS = [
    ("Bidir. GRU", YELLOW, False, ["R11", "R19", "R20"]),
    ("Bidir. Transformer", AQUA, False, ["R14"]),
    ("Bidir. hybrid", ORANGE, False, ["R13", "R22", "R23"]),
    ("Causal Transformer", AQUA, True, ["R21", "R25"]),
    ("Causal hybrid", ORANGE, True, ["R24", "R26", "R27"]),
    ("Forward GRU (4.5M)", YELLOW, True, ["R15"]),
    ("TDS baseline", BLUE, True, ["R01", "R17", "R18"]),
]


def spread(ys, gap):
    """Nudge label positions apart so neighbours are at least `gap` apart (keeps order)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    shift = (sum(pos) - sum(ys[i] for i in order)) / len(pos)  # re-centre the stack
    pos = [p - shift for p in pos]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def main() -> None:
    rows = {r["run"]: r for r in csv.DictReader((REPO / "results_test.csv").open())}
    fig, ax = plt.subplots(figsize=(3.0, 2.45))
    x0, x1 = 0.0, 1.0
    ends = []
    for label, color, causal, runs in MODELS:
        yg = mean(float(rows[r]["greedy_cer"]) for r in runs)
        yb = mean(float(rows[r]["beam_cer"]) for r in runs)
        ax.plot([x0, x1], [yg, yb], ls="-" if causal else (0, (3.5, 2)), color=color, lw=1.6,
                marker="o", ms=4.5, mec="white", mew=0.9, zorder=3 if causal else 2)
        ends.append((label, yb))
    label_y = spread([y for _, y in ends], gap=1.15)
    for (label, yb), ly in zip(ends, label_y):
        ax.plot([x1 + 0.03, x1 + 0.13], [yb, ly], color=GRID, lw=0.7, zorder=1)
        ax.text(x1 + 0.15, ly, f"{label} {yb:.1f}", va="center", ha="left", fontsize=6.5, color=TEXT)
    ax.set_xlim(-0.12, 2.3)
    ax.set_xticks([x0, x1], ["Greedy", "+ char LM"])
    ax.set_ylabel("Test CER (%)")
    ax.set_ylim(5, 27)
    ax.set_yticks([5, 10, 15, 20, 25])
    ax.hlines([5, 10, 15, 20, 25], x0 - 0.08, x1 + 0.03, color=GRID, lw=0.6, zorder=0)
    ax.spines["bottom"].set_bounds(x0, x1)
    handles = [Line2D([], [], color=TEXT2, lw=1.4, ls="-", label="causal"),
               Line2D([], [], color=TEXT2, lw=1.4, ls=(0, (3.5, 2)), label="bidirectional")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.12), ncol=2, frameon=False,
              fontsize=6.5, handlelength=2.2, columnspacing=1.0, borderaxespad=0)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.11)
    out = REPO / "paper" / "figures" / "fig_lm_slope"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", dpi=300)
    fig.savefig(f"{out}.pdf")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
