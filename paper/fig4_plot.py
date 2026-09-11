"""Figure 4: TCGA-KIRC confounded-cohort result, per draw.

Each thin line is one of the 15 random draws of the confounded cohort; the bold
line is the mean over draws. Top row is external balanced accuracy, bottom row is
agreement between the predicted target and the manufacturer on the external set.
p-values are Wilcoxon signed-rank tests across the paired draws.

The table this reads is the output of `fig4_kirc/run_cnn.py`, and a copy of the
run behind the published figure is committed at `results/fig4_kirc_cnn.csv`. That
experiment needs expert tumour masks that are not redistributable (see
`fig4_kirc/README.md`), so the committed table is what makes this figure
reproducible without them.

Usage
-----
    python fig4_plot.py                                  # writes panels/Fig4.png
    python fig4_plot.py --table my_run.csv --out my.png
"""
from __future__ import annotations

import argparse
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

INTERNAL = "#9fb3c8"
EXTERNAL = "#2f5d8a"
AGREE = "#a8553a"
INK = "#33383d"
DRAW = "#98a2ab"

TARGETS = [
    ("T_hi", "T stage\n(T3–4 vs T1–2)"),
    ("stage_hi", "Stage\n(III–IV vs I–II)"),
    ("grade_hi", "Grade\n(G3–4 vs G1–2)"),
]
ARM_LABELS = ["None", "Full\nprotocol"]


def load(path):
    """Table indexed by (target, draw) -> arm -> row."""
    table = collections.defaultdict(dict)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            table[(row["label"], int(row["seed"]))][row["arm"]] = row
    return table


def series(table, label, arm, metric, n_draws):
    return np.array([float(table[(label, s)][arm][metric]) for s in range(n_draws)])


def fmt_p(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def panel(ax, table, label, metric, color, ylim, n_draws):
    raw = series(table, label, "raw", metric, n_draws)
    pro = series(table, label, "processed", metric, n_draws)
    x = np.array([0.0, 1.0])

    for a, b in zip(raw, pro):
        ax.plot(x, [a, b], color=DRAW, lw=0.7, alpha=0.75,
                solid_capstyle="round", zorder=1)
    ax.plot(x, [raw.mean(), pro.mean()], color=color, lw=2.2, marker="o", ms=5,
            zorder=3, clip_on=False)

    ax.axhline(0.5, color=INK, lw=0.9, ls="--", zorder=0)
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylim(*ylim)
    ax.set_xticks(x, ARM_LABELS, fontsize=8)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    p = wilcoxon(pro, raw).pvalue
    ax.text(0.5, 0.965, fmt_p(p), transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color=INK)
    return raw, pro


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table", default="results/fig4_kirc_cnn.csv")
    parser.add_argument("--out", default="panels/Fig4.png")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()

    table = load(args.table)
    n_draws = 1 + max(seed for _, seed in table)

    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.7), sharey=True, sharex=True)
    ext_lim = agr_lim = (0.29, 0.84)

    for col, (label, title) in enumerate(TARGETS):
        top, bottom = axes[0, col], axes[1, col]

        panel(top, table, label, "external", EXTERNAL, ext_lim, n_draws)
        # Internal mean only: it is the metric that fails to reveal the problem.
        int_raw = series(table, label, "raw", "internal", n_draws).mean()
        int_pro = series(table, label, "processed", "internal", n_draws).mean()
        top.plot([0.0, 1.0], [int_raw, int_pro], color=INTERNAL, lw=1.8,
                 ls=(0, (4, 2)), marker="s", ms=4.5, zorder=2, clip_on=False)

        panel(bottom, table, label, "scanner_agreement", AGREE, agr_lim, n_draws)
        top.set_title(title, fontsize=8.5, color=INK, pad=4)

    axes[0, 0].set_ylabel("Balanced accuracy", fontsize=8.5)
    axes[1, 0].set_ylabel("Agreement with\nmanufacturer", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.text(-0.30, 0.5, " chance", fontsize=7, color=INK, va="bottom", ha="left")

    for col in range(3):
        axes[1, col].set_xlabel("Preprocessing", fontsize=8.5)

    handles = [
        plt.Line2D([], [], color=EXTERNAL, lw=2.2, marker="o", ms=5,
                   label=f"External validation (mean of {n_draws} draws)"),
        plt.Line2D([], [], color=DRAW, lw=0.7, alpha=0.75,
                   label=f"A single draw ({n_draws} per panel)"),
        plt.Line2D([], [], color=INTERNAL, lw=1.8, ls=(0, (4, 2)), marker="s", ms=4.5,
                   label=f"Internal validation (mean of {n_draws} draws)"),
        plt.Line2D([], [], color=AGREE, lw=2.2, marker="o", ms=5,
                   label="Agreement with manufacturer (mean)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False, fontsize=8, ncol=2, handlelength=2.0,
               columnspacing=1.8)

    fig.subplots_adjust(left=0.135, right=0.985, top=0.93, bottom=0.215,
                        hspace=0.22, wspace=0.12)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
