"""Figure 2: the same scan stored in each of the eight axis orders.

An archive may store a volume in any of the eight axial anatomical orders, and
the array that comes back differs in every one of them: the anatomy is mirrored
left-for-right, flipped front-to-back, and -- because the slice axis reverses
too -- the same slice index lands at a different level of the body. Panel (a) is
the four superior-first orders, panel (b) the four inferior-first ones, which is
why the two halves of the figure are at different levels of the abdomen even
though the slice index is the same.

Each panel is `ctkit`'s `orient()` called with that axis order, drawn with the
anatomical triad it produces: the first letter runs rightward across the image,
the second upward, the third out of the plane.

Usage
-----
    python fig2_orientations.py --out-dir panels/fig2
    python fig2_orientations.py --series <SeriesInstanceUID> --z 8
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ctkit
from ctkit import RadiologyImage

#: The same series as Figure 1: TCGA-KICH, patient TCGA-KM-8438, "POST ABDOMEN".
DEFAULT_SERIES = "1.3.6.1.4.1.14519.5.2.1.1357.4011.213846823699400886279698296072"

#: The eight axial orders, grouped as the figure groups them.
SUPERIOR = ["RAS", "LAS", "RPS", "LPS"]
INFERIOR = ["RAI", "LAI", "RPI", "LPI"]

WINDOW = (-200, 300)
ARROW = "#e8000b"


def draw_triad(ax, axcodes):
    """The red anatomical triad: where R/L, A/P and S/I point in this array.

    Drawn in axes coordinates so it sits in the same corner whatever the array
    shape is. The in-plane axes are the first two letters; the third is the slice
    axis, drawn as a short diagonal to read as out-of-plane.
    """
    x0, y0 = 0.08, 0.10
    style = dict(color=ARROW, lw=2.2)
    head = dict(head_width=0.035, head_length=0.045, length_includes_head=True)

    # first letter: across the image, to the right
    ax.arrow(x0, y0, 0.20, 0.0, transform=ax.transAxes, **style, **head)
    ax.text(x0 + 0.235, y0, axcodes[0], transform=ax.transAxes, color=ARROW,
            fontsize=13, va="center", ha="left", fontweight="bold")

    # second letter: up the image
    ax.arrow(x0, y0, 0.0, 0.20, transform=ax.transAxes, **style, **head)
    ax.text(x0, y0 + 0.235, axcodes[1], transform=ax.transAxes, color=ARROW,
            fontsize=13, va="bottom", ha="center", fontweight="bold")

    # third letter: the slice axis, out of the plane
    ax.arrow(x0, y0, -0.055, 0.105, transform=ax.transAxes, **style,
             head_width=0.030, head_length=0.040, length_includes_head=True)
    ax.text(x0 - 0.085, y0 + 0.125, axcodes[2], transform=ax.transAxes, color=ARROW,
            fontsize=13, va="bottom", ha="center", fontweight="bold")


def render(ax, image, axcodes, z):
    """One panel: the slice at index `z` of the volume stored in `axcodes` order.

    `imshow` of `rot90` puts the first array axis rightward and the second
    upward, which is the convention the triad is drawn for.
    """
    data = image.array
    z = min(max(int(z), 0), data.shape[2] - 1)
    ax.imshow(np.rot90(data[:, :, z]), cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1])
    ax.set_title(axcodes, fontsize=11, pad=4)
    ax.axis("off")
    draw_triad(ax, axcodes)


def oriented(source, axcodes):
    """A fresh copy of the scan, reoriented to `axcodes`.

    Reloaded each time rather than reoriented in place, so that no panel depends
    on the order the panels happen to be drawn in.
    """
    return RadiologyImage(source, series_id="series").orient(axcodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", default=DEFAULT_SERIES)
    parser.add_argument("--out-dir", default="panels/fig2")
    parser.add_argument("--work-dir", default="data/fig2")
    parser.add_argument("--z", type=int, default=None,
                        help="slice index, the same in every panel (this is the point: "
                             "the same index is a different level once the axis flips)")
    parser.add_argument("--z-fraction", type=float, default=0.17,
                        help="slice index as a fraction of the volume, when --z is unset")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    case = os.path.join(args.work_dir, "series")
    if not os.path.isdir(case):
        ctkit.tcia.download_series(args.series, args.work_dir, convert=True,
                                   series_id="series")
    source = os.path.join(case, "imaging.nii.gz")

    base = RadiologyImage(source, series_id="series")
    print(f"stored as {base.orientation}, shape {base.shape}, "
          f"spacing {tuple(round(float(s), 2) for s in base.spacing)}")
    z = args.z if args.z is not None else int(args.z_fraction * base.shape[2])
    print(f"drawing slice index {z} in every panel\n")

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- the eight panels, each on its own
    for axcodes in SUPERIOR + INFERIOR:
        image = oriented(source, axcodes)
        fig, ax = plt.subplots(figsize=(4, 4))
        render(ax, image, axcodes, z)
        out = os.path.join(args.out_dir, f"{axcodes}.png")
        fig.savefig(out, bbox_inches="tight", dpi=args.dpi)
        plt.close(fig)
        print(f"  {axcodes}  {image.shape}  -> {os.path.basename(out)}")

    # ---- and the two-panel arrangement of the published figure
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.6))
    for col, group in enumerate([SUPERIOR, INFERIOR]):
        for i, axcodes in enumerate(group):
            ax = axes[i // 2, 2 * col + i % 2]
            render(ax, oriented(source, axcodes), axcodes, z)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.92, bottom=0.02,
                        wspace=0.02, hspace=0.08)
    # After the layout is fixed, so the letters sit against the group they label.
    for col, letter in enumerate("ab"):
        x = axes[0, 2 * col].get_position().x0
        fig.text(x - 0.045, 0.985, f"{letter}.", fontsize=22, va="top", ha="left")
    out = os.path.join(args.out_dir, "Fig2.png")
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
