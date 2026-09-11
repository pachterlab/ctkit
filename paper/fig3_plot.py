"""Figure 3, part 2: draw the simulation ablation from the table.

Reads whatever `fig3_simulation.py` wrote, so the figure cannot drift from the
numbers behind it. Left panel is internal and external accuracy, right panel is
how often the model's call matches the scanner on the external split.

Usage
-----
    python fig3_simulation.py                 # writes results/fig3_ablation.csv
    python fig3_plot.py                       # writes panels/Fig3.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INTERNAL = "#b9c6d6"
EXTERNAL = "#2f5d8a"
AGREE = "#a8553a"
INK = "#33383d"

#: Row order in the figure, and the label each key is drawn with. Minus signs
#: are mathtext so that they render as true minus rather than hyphen.
ROWS = [
    ("raw",                 "No preprocessing"),
    ("full",                "Full protocol"),
    ("no_orient",           "$-$ orientation"),
    ("no_clip",             "$-$ clipping"),
    ("no_resample",         "$-$ resampling"),
    ("no_standardize_size", "$-$ crop/pad"),
    ("no_normalize",        "$-$ normalization"),
    ("roi_mask",            "$+$ ROI masking"),
]


def binom_se(p, n):
    return np.sqrt(p * (1 - p) / n)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table", default="results/fig3_ablation.csv")
    parser.add_argument("--out", default="panels/Fig3.png")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()

    table = pd.read_csv(args.table).set_index("key")
    missing = [k for k, _ in ROWS if k not in table.index]
    if missing:
        raise SystemExit(f"{args.table} is missing configurations: {missing}")

    keys = [k for k, _ in ROWS]
    names = [label for _, label in ROWS][::-1]
    internal = table.loc[keys, "internal"].to_numpy()[::-1]
    external = table.loc[keys, "external"].to_numpy()[::-1]
    agree = table.loc[keys, "scanner_agreement"].to_numpy()[::-1]
    n_ext = table.loc[keys, "n_external"].to_numpy()[::-1]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.5, 3.45), sharey=True,
        gridspec_kw=dict(width_ratios=[2.05, 1.0], wspace=0.16),
    )

    # ---- left: accuracy
    ax1.barh(y + 0.20, internal, height=0.38, color=INTERNAL,
             label="Internal validation (same cohort)")
    ax1.barh(y - 0.20, external, height=0.38, xerr=binom_se(external, n_ext),
             color=EXTERNAL, ecolor=INK, error_kw=dict(lw=0.9, capsize=2),
             label="External validation (confound removed)")
    ax1.axvline(0.5, color=INK, lw=0.9, ls="--", zorder=0)
    ax1.set_xlim(0, 1.0)
    ax1.set_xlabel("Classification accuracy", fontsize=9)
    ax1.set_title("Accuracy\n(higher is better)", fontsize=9, loc="left",
                  color=INK, pad=6)

    # ---- right: agreement with scanner identity
    ax2.barh(y, agree, height=0.50, xerr=binom_se(agree, n_ext), color=AGREE,
             ecolor=INK, error_kw=dict(lw=0.9, capsize=2))
    ax2.axvline(0.5, color=INK, lw=0.9, ls="--", zorder=0)
    ax2.set_xlim(0, 1.0)
    ax2.set_xticks([0.0, 0.5, 1.0], ["", "0.5", "1.0"])
    ax2.set_xlabel("Agreement with scanner", fontsize=9)
    ax2.set_title("Reliance on scanner\n(0.50 = none)", fontsize=9, loc="left",
                  color=INK, pad=6)

    for ax in (ax1, ax2):
        ax.set_ylim(-0.60, len(names) + 0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
        ax.text(0.5, len(names) + 0.13, "chance", fontsize=7.5, color=INK,
                va="top", ha="center",
                bbox=dict(fc="white", ec="none", pad=0.8))

    ax1.set_yticks(y, names, fontsize=9)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.58, 0.005),
               frameon=False, fontsize=8, ncol=2, handlelength=1.3,
               handleheight=0.9, columnspacing=1.6)
    fig.subplots_adjust(left=0.205, right=0.985, top=0.855, bottom=0.235)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
