"""Figure 3, part 1: run the two-scanner simulation and write the ablation table.

A synthetic cohort is built on two simulated scanners that differ the way real
ones do -- voxel size, matrix, HU calibration, noise texture, streak artefacts,
stored axis order. In the training and internal-validation splits the scanner is
correlated with the diagnosis; in the external split it is not. A linear probe is
fit on each preprocessing configuration and scored on both.

Nothing here is imported from `ctkit` except the pipeline itself: the cohort, the
model and the scoring are defined in this file so that the figure depends on the
package only through the steps it is measuring.

Usage
-----
    python fig3_simulation.py                         # ~3 minutes, no GPU
    python fig3_simulation.py --root /tmp/confounded --out results/fig3_ablation.csv

The companion notebook `notebooks/scanner_confounding.ipynb` walks through the
same simulation with the reasoning written out; this script is the headless
version that produces the numbers in the figure.
"""
from __future__ import annotations

import argparse
import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, zoom

from ctkit import Dataset, ProcessingConfig

# ----------------------------------------------------------------------
# the two scanners
# ----------------------------------------------------------------------
SCANNERS = {
    "SiteA": dict(
        spacing=(0.9, 0.9, 5.0),   # mm
        shape=(72, 72, 24),
        hu_offset=45.0,            # calibration / contrast-phase shift
        noise=6.0,                 # HU
        blur=1.2,                  # smooth reconstruction kernel
        stored_lps=False,          # stored RAS
        metal_rate=0.35,           # fraction of scans with hyperdense streaks
    ),
    "SiteB": dict(
        spacing=(1.2, 1.2, 2.5),
        shape=(64, 64, 48),
        hu_offset=0.0,
        noise=14.0,
        blur=0.0,
        stored_lps=True,           # stored LPS: arrives mirrored
        metal_rate=0.0,
    ),
}

#: split -> (scans per site, diseased scans per site)
SPLITS = {
    "train":    (50, {"SiteA": 42, "SiteB": 8}),
    "test_int": (40, {"SiteA": 34, "SiteB": 6}),
    "test_ext": (60, {"SiteA": 30, "SiteB": 30}),
}

N_EXTERNAL = 2 * SPLITS["test_ext"][0]

GRID = (16, 16, 8)   # the probe's input resolution
L2 = 1.0             # ridge strength, fixed for every configuration


def synthesize_case(rng, site, disease):
    """One scan and its label mask, as this scanner would have reconstructed it.

    The anatomy is specified in millimetres and Hounsfield units -- that is, in
    the patient -- and then rendered onto whichever voxel grid the scanner uses.
    The disease is the lesion: larger and denser when `disease` is set.
    """
    scanner = SCANNERS[site]
    shape, spacing = scanner["shape"], scanner["spacing"]

    axes = [(np.arange(n) - (n - 1) / 2) * s for n, s in zip(shape, spacing)]
    x, y, z = np.meshgrid(*axes, indexing="ij")

    # ---- the patient: identical physics whichever scanner is used
    body_r = 30.0 + rng.normal(0, 1.5)
    organ_c = np.array([11.0, -5.0, 0.0]) + rng.normal(0, 1.5, 3)
    organ_r = 17.0 + rng.normal(0, 1.0)
    lesion_c = organ_c + np.array([6.0, 0.0, 0.0]) + rng.normal(0, 1.0, 3)
    lesion_r = (10.5 if disease else 6.0) + rng.normal(0, 1.2)
    lesion_hu = (45.0 if disease else 12.0) + rng.normal(0, 10.0)

    body = np.sqrt(x ** 2 + y ** 2) < body_r
    organ = np.sqrt((x - organ_c[0]) ** 2 + (y - organ_c[1]) ** 2 + (z - organ_c[2]) ** 2) < organ_r
    lesion = np.sqrt((x - lesion_c[0]) ** 2 + (y - lesion_c[1]) ** 2 + (z - lesion_c[2]) ** 2) < lesion_r

    data = np.full(shape, -1000.0, dtype=np.float32)   # air
    data[body] = 40.0
    data[organ] = 60.0
    data[lesion] = 60.0 + lesion_hu

    mask = np.zeros(shape, dtype=np.uint8)
    mask[organ] = 1       # ctkit's convention: 1 = organ, 2 = tumour
    mask[lesion] = 2

    # ---- the scanner: noise, kernel, calibration, artefacts
    data = data + rng.normal(0, scanner["noise"], shape)
    if scanner["blur"]:
        data = gaussian_filter(data, scanner["blur"])
    data += scanner["hu_offset"]
    if rng.random() < scanner["metal_rate"]:
        for _ in range(rng.integers(3, 8)):
            i, j, k = (rng.integers(0, n) for n in shape)
            data[max(0, i - 1):i + 2, max(0, j - 1):j + 2, k] = rng.uniform(1800, 3000)

    # ---- how the archive stores it. A negative affine entry means the array is
    # held in the opposite direction, so the anatomy comes back mirrored until
    # something reorients it.
    sx, sy, sz = spacing
    if scanner["stored_lps"]:
        data, mask = data[::-1, ::-1, :], mask[::-1, ::-1, :]
        sx, sy = -sx, -sy
    affine = np.diag([sx, sy, sz, 1.0])
    affine[:3, 3] = -np.array([sx, sy, sz]) * (np.array(shape) - 1) / 2
    return nib.Nifti1Image(data, affine), nib.Nifti1Image(mask, affine)


def build_cohort(root, seed=0):
    """Write the cohort as NIfTI, one directory per case, and return the labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, (n, n_diseased) in SPLITS.items():
        for site in SCANNERS:
            draw = np.array([1] * n_diseased[site] + [0] * (n - n_diseased[site]))
            rng.shuffle(draw)
            for i, disease in enumerate(draw):
                image, mask = synthesize_case(rng, site, int(disease))
                case = f"{site}_{i:03d}"
                out = os.path.join(root, split, case)
                os.makedirs(out, exist_ok=True)
                nib.save(image, os.path.join(out, "imaging.nii.gz"))
                nib.save(mask, os.path.join(out, "segmentation.nii.gz"))
                rows.append(dict(split=split, series_id=case, site=site,
                                 disease=int(disease)))
    labels = pd.DataFrame(rows)
    labels.to_csv(os.path.join(root, "labels.csv"), index=False)
    return labels


# ----------------------------------------------------------------------
# the probe
# ----------------------------------------------------------------------
def to_tensor(arrays):
    """Every volume onto one small grid, flattened.

    The rescaling is naive on purpose: it stands in for whatever a training
    script does when the shapes in a cohort do not match.
    """
    return np.stack([
        zoom(np.asarray(a, dtype=np.float32),
             [g / s for g, s in zip(GRID, a.shape)], order=1).ravel()
        for a in arrays
    ])


def fit_ridge(X, y, l2=L2):
    """Ridge regression on +/-1 targets, solved exactly through the dual."""
    t = 2.0 * np.asarray(y, dtype=float) - 1.0
    intercept, n = t.mean(), len(t)
    dual = np.linalg.solve(X @ X.T + l2 * n * np.eye(n), t - intercept)
    return X.T @ dual, intercept


def accuracy(model, X, y):
    weights, intercept = model
    return float((((X @ weights + intercept) > 0).astype(int) == np.asarray(y)).mean())


# ----------------------------------------------------------------------
# one configuration
# ----------------------------------------------------------------------
class Runner:
    """Fits the probe under one preprocessing configuration and scores it.

    Splits are cached by config, so the ablations below re-use the processed
    volumes of any configuration that resolves to the same protocol.
    """

    def __init__(self, root, labels):
        self.root = root
        self.labels = labels
        self.cache = {}

    def load_split(self, split, config):
        data = Dataset(os.path.join(self.root, split))
        if config is None:
            arrays, series_ids = [], []
            for image in data:
                arrays.append(image.array.copy())
                series_ids.append(image.series_id)
                image.unload()
        else:
            processed = data.process(config, progress=False)
            arrays = [image.array for image in processed]
            series_ids = processed.series_ids

        rows = self.labels[self.labels.split == split].set_index("series_id").loc[series_ids]
        return arrays, rows.disease.to_numpy(), (rows.site == "SiteA").astype(int).to_numpy()

    def run(self, key, label, config):
        if config is not None:
            # The protocol is fixed on the training cohort and then applied
            # unchanged to both test sets: target_shape is a property of the
            # study, not something each split gets to re-measure.
            config = Dataset(os.path.join(self.root, "train")).resolve_config(
                config, progress=False)

        cache_key = repr(config)
        if cache_key not in self.cache:
            self.cache[cache_key] = {s: self.load_split(s, config) for s in SPLITS}
        data = self.cache[cache_key]

        X = {s: to_tensor(arrays) for s, (arrays, _, _) in data.items()}
        mean, sd = X["train"].mean(0), X["train"].std(0) + 1e-6
        X = {s: (values - mean) / sd for s, values in X.items()}

        model = fit_ridge(X["train"], data["train"][1])
        external_site = data["test_ext"][2]
        site_accuracy = accuracy(model, X["test_ext"], external_site)
        return {
            "key": key,
            "config": label,
            "train": accuracy(model, X["train"], data["train"][1]),
            "internal": accuracy(model, X["test_int"], data["test_int"][1]),
            "external": accuracy(model, X["test_ext"], data["test_ext"][1]),
            # On the external split, site and diagnosis are independent, so
            # whatever agreement is left between the model's call and the site
            # is the model reading the scanner.
            "scanner_agreement": max(site_accuracy, 1 - site_accuracy),
            "n_external": N_EXTERNAL,
        }


# The full protocol: one axis order, one intensity range, one voxel grid, one
# array shape, one intensity scale. The ROI steps are held out -- they are about
# where to look, not about the scanner -- and added back as the last row.
PROTOCOL = ProcessingConfig(
    orient=True, target_orientation="RAS",
    clip=True, clip_min=-200, clip_max=300,
    resample=True, target_spacing=(1.0, 1.0, 3.0),
    standardize_size=True, target_shape=None,   # None: measure it on the cohort
    normalize=True, normalization_method="volume",
    segment=False, mask=False,
)

#: (key, label as it appears in the figure, config). `None` means raw volumes.
CONFIGURATIONS = [
    ("raw",                  "No preprocessing",  None),
    ("full",                 "Full protocol",     PROTOCOL),
    ("no_orient",            "- orientation",     PROTOCOL.replace(orient=False)),
    ("no_clip",              "- clipping",        PROTOCOL.replace(clip=False)),
    ("no_resample",          "- resampling",      PROTOCOL.replace(resample=False)),
    ("no_standardize_size",  "- crop/pad",        PROTOCOL.replace(standardize_size=False)),
    ("no_normalize",         "- normalization",   PROTOCOL.replace(normalize=False)),
    ("roi_mask",             "+ ROI masking",
     PROTOCOL.replace(mask=True, crop_to_mask=True, crop_padding=5)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="data/confounded",
                        help="where to write the synthetic cohort")
    parser.add_argument("--out", default="results/fig3_ablation.csv",
                        help="where to write the ablation table")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start = time.time()
    labels = build_cohort(args.root, seed=args.seed)
    print(f"{len(labels)} scans written to {args.root} in {time.time() - start:.0f}s")

    runner = Runner(args.root, labels)
    rows = []
    for key, label, config in CONFIGURATIONS:
        row = runner.run(key, label, config)
        rows.append(row)
        print(f"  {label:18s} internal {row['internal']:.2f}  "
              f"external {row['external']:.2f}  scanner {row['scanner_agreement']:.2f}",
              flush=True)

    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out} in {time.time() - start:.0f}s total")


if __name__ == "__main__":
    main()
