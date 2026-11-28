# Quick start

Construct a cohort or a scan, then call the steps on it.

## A cohort

```python
import ctkit

ctkit.download("tcga-kirc", "data/raw", limit=20)

data = ctkit.Dataset("data/raw")
data.filter(min_slices=25).process("tcga-kirc", out_dir="data/processed")
```

The `tcga-kirc` protocol segments the kidneys, so it needs `ctkit[all]`.

{func}`~ctkit.download` returns the cohort, so fetching and processing is one
line:

```python
ctkit.download("tcga-kirc", "data/raw", limit=20).process(
    "tcga-kirc", out_dir="data/processed"
)
```

and {func}`~ctkit.download_series` does the same for a single
SeriesInstanceUID:

```python
ctkit.download_series(uid).process("tcga-kirc").save("data/processed/case.nii.gz")
```

## One scan

The same steps chain on a {class}`~ctkit.RadiologyImage`, modifying it in
place:

```python
scan = ctkit.RadiologyImage("case/imaging.nii.gz", mask="case/segmentation.nii.gz")
scan.orient().clip(-200, 300).resample((0.8, 0.8, 3.0)).save("processed/case.nii.gz")
```

## Functions

Each step is also a function that takes whatever you have — a path, an array,
a scan, or a cohort — and returns the same kind of thing:

```python
ctkit.clip("case/imaging.nii.gz", -200, 300)   # -> RadiologyImage
ctkit.orient("data/raw")                       # -> Dataset, every series reoriented
```

Nothing is written to disk until `save()`; intermediate volumes only ever exist
in memory.

## Finding data

```python
ctkit.list_datasets()            # curated collections, with their protocols
ctkit.get_dataset_info("tcga-kirc")
ctkit.list_collections()         # everything on TCIA
```
