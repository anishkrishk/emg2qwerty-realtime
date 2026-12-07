"""Build the paper's figures and tables from results_val.csv / results_test.csv.

Outputs (paper/figures/*.pdf + .png previews, paper/tables/*.tex):
  fig_latency_tradeoff  CER vs median keystroke delay for causal models
  fig_sensing           CER vs electrodes per band, and vs sampling rate
  main_results.tex      Table 1: params, val/test CER (greedy, +LM), delay
  error_breakdown.tex   Table 2: wrong / missed / extra characters + top confusions

Usage (repo root):  python scripts/make_figures.py [--split test|val]
--split picks the results used by the figures and Table 2 (default: test if
results_test.csv exists, else val). Table 1 always shows both splits.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FIG_DIR, TAB_DIR = REPO / "paper" / "figures", REPO / "paper" / "tables"

# Model groups: label -> runs (seeds of the same configuration).
BIDIRECTIONAL = [
    ("Bidirectional GRU", ["R11", "R19", "R20"]),
    ("CNN+GRU hybrid", ["R13", "R22", "R23"]),
    ("Transformer", ["R14"]),
]
CAUSAL = [
    ("TDS conv (baseline)", ["R01", "R17", "R18"]),
    ("TDS conv, 0 ms post-window", ["R02"]),
    ("Causal CNN+GRU hybrid", ["R24", "R26", "R27"]),
    ("Causal Transformer", ["R21", "R25"]),
    ("Forward GRU (4.5M)", ["R15"]),
    ("Forward GRU (2.0M)", ["R12"]),
]
ERROR_ROWS = ["TDS conv (baseline)", "Causal CNN+GRU hybrid", "Causal Transformer",
              "Bidirectional GRU", "CNN+GRU hybrid", "Transformer"]
LATENCY_SWEEP = [("0 ms", ["R02"]), ("100 ms", ["R01", "R17", "R18"]),
                 ("250 ms", ["R03"]), ("500 ms", ["R04"])]
ELECTRODES = [(16, ["R01", "R17", "R18"]), (8, ["R05"]), (4, ["R06"]), (2, ["R07"])]
SAMPLE_RATES = [(2000, ["R01", "R17", "R18"]), (1000, ["R08"]), (500, ["R09"]), (250, ["R10"])]

# Validated categorical slots (dataviz reference palette, light mode, all-pairs safe
# for 3 hues); everything else is neutral gray. Text stays in text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, TEXT, TEXT2, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
})


def load(split: str) -> pd.DataFrame | None:
    path = REPO / f"results_{split}.csv"
    return pd.read_csv(path).set_index("run") if path.exists() else None


def stat(df, runs, col):
    """Mean and s.d. over the runs that exist (s.d. = 0 for a single run)."""
    if df is None or col not in df.columns:
        return None, None, 0
    vals = df.reindex([r for r in runs if r in df.index])[col].dropna()
    if vals.empty:
        return None, None, 0
    return vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0), len(vals)


def fmt(mean, sd, n, bold=False):
    if mean is None:
        return "--"
    s = f"{mean:.1f} $\\pm$ {sd:.1f}" if n > 1 else f"{mean:.1f}"
    return f"\\textbf{{{s}}}" if bold else s


# ---------------------------------------------------------------- tables
def main_table(val, test):
    cols = [(val, "greedy_cer"), (test, "greedy_cer"), (test, "beam_cer")]
    lines = [
        r"\begin{tabular}{lrcccr}", r"\toprule",
        r"Model & Params & Val CER & Test CER & Test CER & Delay \\",
        r" & (M) & greedy & greedy & + LM & (ms) \\", r"\midrule",
    ]
    for block_name, block in [("Bidirectional (needs future input)", BIDIRECTIONAL),
                              ("Causal (streamable)", CAUSAL)]:
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{block_name}}}}} \\")
        stats = [[stat(df, runs, c) for df, c in cols] for _, runs in block]
        best = [min((s[i][0] for s in stats if s[i][0] is not None), default=None) for i in range(3)]
        for (label, runs), row in zip(block, stats):
            params, _, _ = stat(val, runs, "params_M")
            delay, _, nd = stat(test if test is not None else val, runs, "delay_median_ms")
            cells = [fmt(m, sd, n, bold=(m is not None and m == best[i])) for i, (m, sd, n) in enumerate(row)]
            delay_s = f"{delay:.0f}" if (delay is not None and block is CAUSAL) else "--"
            params_s = f"{params:.1f}" if params is not None else "--"
            lines.append(f"\\quad {label} & {params_s} & " + " & ".join(cells) + f" & {delay_s} \\\\")
        lines.append(r"\midrule" if block is BIDIRECTIONAL else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def tex_char(c: str) -> str:
    named = {" ": r"\textvisiblespace{}", "\u232b": "BS", "\u23ce": "RET", "\u21e7": "SHIFT"}
    if c in named:
        return named[c]
    return {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(
        c, ("\\" + c) if c in "#$%&_{}" else c)


def top_confusions(text, k=3):
    pairs = re.findall(r"(.)>(.):(\d+)", text if isinstance(text, str) else "")[:k]
    return ", ".join(f"\\texttt{{{tex_char(t)}}}$\\to$\\texttt{{{tex_char(p)}}}" for t, p, _ in pairs) or "--"


def error_table(df):
    groups = dict(BIDIRECTIONAL + CAUSAL)
    lines = [r"\begin{tabular}{lcccl}", r"\toprule",
             r"Model & Wrong & Missed & Extra & Top confusions (typed$\to$output) \\", r"\midrule"]
    for label in ERROR_ROWS:
        runs = groups[label]
        cells = [fmt(*stat(df, runs, f"greedy_{c}_rate")) for c in ("wrong", "missed", "extra")]
        first = next((r for r in runs if df is not None and r in df.index), None)
        conf = top_confusions(df.loc[first, "greedy_top_confusions"]) if first else "--"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {conf} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figures
def latency_figure(df, split):
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    # Bidirectional models need future input: show their range as a reference band.
    bi = [stat(df, runs, "greedy_cer")[0] for _, runs in BIDIRECTIONAL]
    bi = [b for b in bi if b is not None]
    if bi:
        ax.axhspan(min(bi), max(bi), color=GRAY, alpha=0.18, lw=0)
        ax.text(0.99, max(bi) + 0.25, "bidirectional models (need future input)",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=TEXT2, fontsize=7)

    # TDS baseline: post-window context sweep (line through 0/100/250/500 ms).
    pts = [(lbl, *stat(df, runs, "delay_median_ms")[:1], *stat(df, runs, "greedy_cer")[:2])
           for lbl, runs in LATENCY_SWEEP]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    if pts:
        x, y, e = [p[1] for p in pts], [p[2] for p in pts], [p[3] for p in pts]
        ax.plot(x, y, "-", color=BLUE, lw=1.5, zorder=2)
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5.5, color=BLUE, mec="white", mew=1.2,
                    elinewidth=1, capsize=2, zorder=3)
        offsets = {"0 ms": (-4, 6), "100 ms": (5, 6), "250 ms": (5, -11), "500 ms": (5, 4)}
        for lbl, xi, yi, _ in pts:
            ax.annotate(lbl, (xi, yi), xytext=offsets.get(lbl, (5, 5)), textcoords="offset points",
                        color=TEXT, fontsize=7, ha="right" if lbl == "0 ms" else "left")
        handle = Line2D([], [], color=BLUE, marker="o", ms=5, mec="white", lw=1.5,
                        label="TDS conv baseline, post-window context 0 / 100 / 250 / 500 ms")
        ax.legend(handles=[handle], loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False,
                  fontsize=7, borderaxespad=0.2)  # above the plot, clear of every point label

    # Other causal models: two highlighted hues, the rest gray; every point labeled.
    others = [("Causal CNN+GRU hybrid", ["R24", "R26", "R27"], ORANGE, (6, -11), "left"),
              ("Causal Transformer", ["R21", "R25"], AQUA, (6, 4), "left"),
              ("Forward GRU (4.5M)", ["R15"], YELLOW, (6, 2), "left"),
              ("Forward GRU (2.0M)", ["R12"], YELLOW, (6, 2), "left")]
    for label, runs, color, off, ha in others:
        xm = stat(df, runs, "delay_median_ms")[0]
        ym, ysd, n = stat(df, runs, "greedy_cer")
        if xm is None or ym is None:
            continue
        ax.errorbar([xm], [ym], yerr=[ysd] if n > 1 else None, fmt="o", ms=5.5, color=color,
                    mec="white", mew=1.2, elinewidth=1, capsize=2, zorder=3)
        ax.annotate(label, (xm, ym), xytext=off, textcoords="offset points", color=TEXT,
                    fontsize=7, ha=ha, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    ax.set_xlabel("Median keystroke delay (ms): emission time minus key press")
    ax.set_ylabel(f"CER (%), {split}, greedy")
    ax.axvline(0, color=TEXT2, lw=0.6, ls=":", zorder=1)
    ax.text(1.5, 0.98, "key press", transform=ax.get_xaxis_transform(), ha="left", va="top",
            color=TEXT2, fontsize=6.5)
    fig.tight_layout()
    return fig


def sensing_figure(df, split):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    base_m, base_sd, _ = stat(df, ["R01", "R17", "R18"], "greedy_cer")
    panels = [(axes[0], ELECTRODES, "Electrodes per band", [2, 4, 8, 16], lambda v: str(v)),
              (axes[1], SAMPLE_RATES, "Sampling rate (Hz)", [250, 500, 1000, 2000],
               lambda v: f"{v // 1000}k" if v >= 1000 else str(v))]
    for ax, series, xlabel, ticks, ticklabel in panels:
        pts = [(v, *stat(df, runs, "greedy_cer")[:2]) for v, runs in series]
        pts = sorted([p for p in pts if p[1] is not None])
        if base_m is not None:
            ax.axhspan(base_m - base_sd, base_m + base_sd, color=BLUE, alpha=0.12, lw=0)
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        fmt="-o", ms=5, color=BLUE, mec="white", mew=1.1, elinewidth=1, capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [ticklabel(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(f"CER (%), {split}, greedy")
    if base_m is not None:
        axes[0].set_ylim(bottom=base_m - base_sd - 2.5)
        axes[0].text(0.03, base_m - base_sd - 0.4, "baseline \u00b11 s.d. (3 seeds)",
                     transform=axes[0].get_yaxis_transform(), ha="left", va="top", color=TEXT2, fontsize=6.5)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default=None)
    args = parser.parse_args()
    val, test = load("val"), load("test")
    split = args.split or ("test" if test is not None else "val")
    df = test if split == "test" else val

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "main_results.tex").write_text(main_table(val, test))
    (TAB_DIR / "error_breakdown.tex").write_text(error_table(df))
    for name, fig in [("fig_latency_tradeoff", latency_figure(df, split)),
                      ("fig_sensing", sensing_figure(df, split))]:
        fig.savefig(FIG_DIR / f"{name}.pdf")
        fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
        plt.close(fig)
    print(f"Figures ({split}) -> {FIG_DIR}\nTables -> {TAB_DIR}")


if __name__ == "__main__":
    main()
