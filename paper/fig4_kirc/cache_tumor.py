"""Cache tumour crops from the expert-segmented TCGA-KIRC volumes.

For each patient, the tumour label is found in the expert mask, the volume is
cropped to its bounding box with a small margin, and the crop is rescaled onto
one fixed grid. Two arms come out of the same loop:

    raw       : the volume in its archived geometry, reoriented only
    processed : the volume after the ctkit protocol -- reoriented, clipped to
                [-200, 300] HU, resampled to a common voxel size

Both arms are cropped to the same anatomy, so the only thing that differs
between them is the preprocessing. Normalization is applied later, at training
time, because it depends on the training split.

The input directory is one subdirectory per patient, each holding the two image
volumes and their masks, as written by the processing protocol. Those masks are
expert contours that are not redistributable -- see README.md.

Usage
-----
    python cache_tumor.py --root /path/to/nifti_usc --out tumor_grid.npz
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

GRID = (32, 32, 16)     # the model's input shape
MARGIN = 4              # voxels of context kept around the tumour bounding box
TUMOUR_LABEL = 2        # ctkit's convention: 1 = organ, 2 = tumour

#: arm -> (image filename suffix, mask filename)
ARMS = {
    "raw": ("_oriented.nii.gz", "segmentation.nii.gz"),
    "processed": ("_oriented_clipped_resampled.nii.gz", "segmentation_resampled.nii.gz"),
}


def load3(path):
    """A 3D array from a NIfTI file, dropping any trailing singleton axes."""
    a = np.asanyarray(nib.load(path).dataobj)
    while a.ndim > 3:
        a = a[..., 0]
    return a


def crop_one(case_dir, suffix, mask_name):
    """The tumour crop for one patient and one arm, on the model's grid."""
    candidates = [f for f in glob.glob(os.path.join(case_dir, "*" + suffix))
                  if not os.path.basename(f).startswith("segmentation")]
    if len(candidates) != 1:
        raise ValueError(f"{len(candidates)} images matching *{suffix}")

    a = load3(candidates[0]).astype(np.float32)
    m = np.rint(load3(os.path.join(case_dir, mask_name))) == TUMOUR_LABEL
    if a.shape != m.shape:
        raise ValueError(f"image {a.shape} and mask {m.shape} disagree")

    nz = np.argwhere(m)
    if len(nz) <= 10:
        raise ValueError("tumour mask is empty")
    lo = np.maximum(nz.min(0) - MARGIN, 0)
    hi = np.minimum(nz.max(0) + MARGIN + 1, a.shape)
    crop = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return zoom(crop, [g / s for g, s in zip(GRID, crop.shape)], order=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True,
                        help="directory of per-patient subdirectories")
    parser.add_argument("--out", required=True, help="output .npz")
    args = parser.parse_args()

    out = {k: [] for k in ARMS}
    kept = []
    t0 = time.time()

    for pid in sorted(os.listdir(args.root)):
        case_dir = os.path.join(args.root, pid)
        if not os.path.isdir(case_dir):
            continue
        try:
            crops = {arm: crop_one(case_dir, suffix, mask)
                     for arm, (suffix, mask) in ARMS.items()}
        except Exception as e:
            print("skip", pid, type(e).__name__, e, flush=True)
            continue
        for arm, crop in crops.items():
            out[arm].append(crop)
        kept.append(pid)

    np.savez_compressed(args.out, patient=np.array(kept),
                        **{k: np.stack(v) for k, v in out.items()})
    print(f"done {len(kept)} patients in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
