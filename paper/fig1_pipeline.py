"""Figure 1: the pipeline schematic -- one panel per step, plus the cost table.

Runs the protocol on a single public TCIA series, saving the volume as it looks
after each step and recording what that step cost in wall time, peak resident
memory and bytes written. Those are the three rows of numbers along the bottom of
the figure, and the thumbnails above them.

The published figure arranges these panels into boxes and arrows and substitutes
drawn artwork for three of the steps (the funnel for filtering, the .dcm/.nii
icons for conversion, the network for the model). Everything that is a picture of
data is written here.

Usage
-----
    python fig1_pipeline.py --out-dir panels/fig1
    python fig1_pipeline.py --series <SeriesInstanceUID> --skip-segmentation

Segmentation needs TotalSegmentator (`pip install 'ctkit[segmentation]'`) and is
by far the slowest step; `--skip-segmentation` runs everything else and leaves the
steps that depend on a mask out of the table.

Peak memory needs `psutil`. Without it the timing and storage columns are still
measured and the memory column is left empty.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ctkit
from ctkit import ProcessingConfig, QCCriteria, RadiologyImage

#: TCGA-KICH, patient TCGA-KM-8438, "POST ABDOMEN", 47 slices, GE. A contrast
#: abdominal CT that covers both kidneys, so the segmentation and ROI steps have
#: something to find. Any CT series works; this one is pinned so that the panels
#: are the same every time the script is run.
DEFAULT_SERIES = "1.3.6.1.4.1.14519.5.2.1.1357.4011.213846823699400886279698296072"
DEFAULT_DATASET = "tcga-kich"

WINDOW = (-200, 300)     # the display window for panels, in HU


# ----------------------------------------------------------------------
# cost of one step
# ----------------------------------------------------------------------
def _dir_size_bytes(path):
    """Bytes on disk under `path`, or 0 if it does not exist yet."""
    if not path or not os.path.exists(path):
        return 0
    try:
        return int(subprocess.check_output(["du", "-sb", path]).split()[0])
    except Exception:
        total = 0
        for root, _, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        return total


class Cost:
    """Wall time, peak RSS of the process tree, and bytes written by a step.

    Memory is sampled rather than taken from a high-water mark so that a step
    which spawns a child -- dcm2niix, TotalSegmentator -- is charged for the
    child as well.
    """

    def __init__(self, disk_path=None, interval=0.1):
        self.disk_path = disk_path
        self.interval = interval
        self.peak_bytes = None
        self._running = False

    def __enter__(self):
        try:
            import psutil
            self._process = psutil.Process()
            self._psutil = psutil
        except ImportError:
            self._process = None

        self._start_disk = _dir_size_bytes(self.disk_path)
        self._start_time = time.time()

        if self._process is not None:
            self.peak_bytes = 0
            self._running = True
            self._thread = threading.Thread(target=self._monitor, daemon=True)
            self._thread.start()
        return self

    def _monitor(self):
        while self._running:
            try:
                total = self._process.memory_info().rss
                for child in self._process.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except self._psutil.NoSuchProcess:
                        pass
                self.peak_bytes = max(self.peak_bytes, total)
            except self._psutil.NoSuchProcess:
                pass
            time.sleep(self.interval)

    def __exit__(self, *exc):
        if self._process is not None:
            self._running = False
            self._thread.join()
        self.seconds = time.time() - self._start_time
        self.disk_bytes = _dir_size_bytes(self.disk_path) - self._start_disk
        return False

    def row(self, step):
        return {
            "step": step,
            "seconds": round(self.seconds, 2),
            "peak_memory_gb": (round(self.peak_bytes / 1e9, 2)
                               if self.peak_bytes is not None else np.nan),
            "written_mb": round(self.disk_bytes / 1e6, 2),
        }


# ----------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------
def panel(image, out_path, overlay_mask=False, window=WINDOW, z=None):
    """One slice of the volume as it stands, written as a PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ax = image.plot(z=z, overlay_mask=overlay_mask, window=window,
                    out_path=out_path, title="")
    plt.close(ax.figure)
    print(f"  {os.path.basename(out_path):24s} {image.shape}  "
          f"{tuple(round(float(s), 2) for s in image.spacing)}")


def grid_panel(image, out_path, window=WINDOW, z=None, lines=8):
    """The resampling panel: the same slice with a sampling lattice drawn on it.

    Resampling is the one step whose effect is invisible in the picture -- the
    anatomy does not move, the grid under it changes -- so the figure draws the
    grid. `lines` is how many divisions to show, not the voxel size, which is far
    too fine to see at thumbnail scale.
    """
    data = image.array
    z = data.shape[2] // 2 if z is None else int(z)
    plane = np.rot90(data[:, :, z])
    vmin, vmax = window if window else (None, None)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(plane, cmap="gray", vmin=vmin, vmax=vmax)
    for x in np.linspace(0, plane.shape[1], lines + 1):
        ax.axvline(x - 0.5, color="white", lw=1.4, alpha=0.85)
    for y in np.linspace(0, plane.shape[0], lines + 1):
        ax.axhline(y - 0.5, color="white", lw=1.4, alpha=0.85)
    ax.set_xlim(-0.5, plane.shape[1] - 0.5)
    ax.set_ylim(plane.shape[0] - 0.5, -0.5)
    ax.axis("off")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  {os.path.basename(out_path):24s} sampling grid, {lines} divisions")


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", default=DEFAULT_SERIES,
                        help="SeriesInstanceUID to run the pipeline on")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="collection the series belongs to, for its curated settings")
    parser.add_argument("--out-dir", default="panels/fig1")
    parser.add_argument("--work-dir", default="data/fig1",
                        help="scratch directory for the downloaded and per-step volumes")
    parser.add_argument("--table", default="results/fig1_pipeline_cost.csv")
    parser.add_argument("--z", type=int, default=None,
                        help="slice to draw; by default the slice with the most mask, "
                             "or the middle slice before there is one")
    parser.add_argument("--skip-segmentation", action="store_true",
                        help="skip TotalSegmentator and the steps that need a mask")
    parser.add_argument("--keep", action="store_true",
                        help="keep the scratch directory instead of reusing/clearing it")
    args = parser.parse_args()

    config = ProcessingConfig.for_dataset(args.dataset)
    print(config.describe(), "\n")

    work = args.work_dir
    if not args.keep and os.path.isdir(work):
        shutil.rmtree(work)
    dicom_dir = os.path.join(work, "dicom")
    steps_dir = os.path.join(work, "steps")
    os.makedirs(steps_dir, exist_ok=True)

    rows = []

    def save(image, name):
        """Write the volume as this step leaves it, and charge the step for it."""
        out = os.path.join(steps_dir, name)
        os.makedirs(out, exist_ok=True)
        image.save(out, save_mask=image.has_mask)

    # ---- 1. download (DICOM, unconverted, so conversion can be timed on its own)
    with Cost(dicom_dir) as cost:
        # `download` takes a collection; this is the single-series entry point.
        # `convert=False` keeps the DICOM slices, so the conversion below is a
        # step of its own with a cost of its own rather than part of the fetch.
        ctkit.download_series(args.series, dicom_dir, convert=False,
                              series_id="series")
    rows.append(cost.row("download"))

    raw_dicom = os.path.join(dicom_dir, "series")
    if not os.path.isdir(raw_dicom):          # some versions write straight in
        raw_dicom = dicom_dir

    # ---- 2. filter: the header checks, which read no pixel data
    with Cost() as cost:
        criteria = QCCriteria(min_slices=25)
        report = ctkit.check(raw_dicom, criteria=criteria)
    rows.append(cost.row("filter"))
    print("QC:", report, "\n")

    # ---- 3. DICOM -> NIfTI
    nifti_dir = os.path.join(steps_dir, "converted")
    with Cost(nifti_dir) as cost:
        volume = ctkit.dicom_to_nifti(raw_dicom)
        scan = RadiologyImage(volume, series_id="series")
        os.makedirs(nifti_dir, exist_ok=True)
        scan.save(nifti_dir)
    rows.append(cost.row("dicom_to_nifti"))
    panel(scan, os.path.join(args.out_dir, "01_converted.png"), z=args.z)

    # ---- 4. orientation
    with Cost(os.path.join(steps_dir, "oriented")) as cost:
        scan.orient(config.target_orientation)
        save(scan, "oriented")
    rows.append(cost.row("orient"))
    panel(scan, os.path.join(args.out_dir, "02_oriented.png"), z=args.z)

    # ---- 5. segmentation
    if args.skip_segmentation:
        print("  segmentation skipped\n")
    else:
        with Cost(os.path.join(steps_dir, "segmented")) as cost:
            scan.segment(organs=config.organs, task=config.totalsegmentator_task)
            save(scan, "segmented")
        rows.append(cost.row("segment"))
        panel(scan, os.path.join(args.out_dir, "03_segmented.png"),
              overlay_mask=True, z=args.z)

    # ---- 6. intensity clipping
    with Cost(os.path.join(steps_dir, "clipped")) as cost:
        scan.clip(config.clip_min, config.clip_max)
        save(scan, "clipped")
    rows.append(cost.row("clip"))
    panel(scan, os.path.join(args.out_dir, "04_clipped.png"),
          overlay_mask=scan.has_mask, z=args.z)

    # ---- 7. resampling
    with Cost(os.path.join(steps_dir, "resampled")) as cost:
        scan.resample(config.target_spacing)
        save(scan, "resampled")
    rows.append(cost.row("resample"))
    panel(scan, os.path.join(args.out_dir, "05_resampled.png"),
          overlay_mask=scan.has_mask, z=args.z)
    grid_panel(scan, os.path.join(args.out_dir, "05_resampled_grid.png"), z=args.z)

    # ---- 8. mask and crop to the region of interest
    if scan.has_mask:
        with Cost(os.path.join(steps_dir, "masked")) as cost:
            scan.apply_mask(crop=True, padding=config.crop_padding)
            save(scan, "masked")
        rows.append(cost.row("apply_mask"))
        panel(scan, os.path.join(args.out_dir, "06_masked.png"),
              window=None, z=args.z)

    # ---- 9. crop/pad to one array shape
    # In a cohort this is the 95th-percentile shape, measured by the dataset. On
    # a single series there is nothing to measure, so the shape is given here.
    target = config.target_shape or tuple(int(round(n / 8) * 8) for n in scan.shape)
    with Cost(os.path.join(steps_dir, "standardized")) as cost:
        scan.standardize_size(*target)
        save(scan, "standardized")
    rows.append(cost.row("standardize_size"))
    panel(scan, os.path.join(args.out_dir, "07_standardized.png"),
          window=None, z=args.z)

    # ---- 10. normalization
    with Cost(os.path.join(steps_dir, "normalized")) as cost:
        scan.normalize(config.normalization_method)
        save(scan, "normalized")
    rows.append(cost.row("normalize"))
    panel(scan, os.path.join(args.out_dir, "08_normalized.png"),
          window=None, z=args.z)

    table = pd.DataFrame(rows)
    table.loc[len(table)] = {
        "step": "total",
        "seconds": round(table.seconds.sum(), 2),
        "peak_memory_gb": table.peak_memory_gb.max(),
        "written_mb": round(table.written_mb.sum(), 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.table)), exist_ok=True)
    table.to_csv(args.table, index=False)
    print("\n" + table.to_string(index=False))
    print(f"\npanels in {args.out_dir}, costs in {args.table}")
    print("The costs are machine-dependent; the published figure reports a run on "
          "one 16-core node.")


if __name__ == "__main__":
    main()
