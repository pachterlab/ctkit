# Reproducibility

Every run that writes a cohort to disk writes `processing_config.yaml` next to
it. To reproduce a dataset, or to hand one to a collaborator:

```python
ctkit.Dataset("data/raw").process(
    "data/processed/processing_config.yaml", out_dir="rerun"
)
```

{func}`~ctkit.process` takes a protocol as a {class}`~ctkit.ProcessingConfig`,
a path to a saved one, or the name of a collection whose curated protocol to
use.

## The processing report

Beside `processing_config.yaml`, every run with an `out_dir` writes
`processing_report.md`, a readable account of the run, and
`processing_report.json`, the same facts for code. The report covers:

- what discovery found: series, masks, how each mask was recognized (by
  filename, by DICOM Modality, or by its voxels), masks no image claimed, and
  files that were ignored;
- what quality control excluded, grouped by reason, with every excluded series
  listed (call `filter()` before `process()` to include this);
- which series failed during processing, and the error for each;
- the protocol, in words and as YAML;
- the array shapes, voxel spacings and merged mask labels that came out.

Series that fail during processing are also listed on the returned dataset's
`run_log["failures"]`. Pass `report=False` (or `--no-report` on the command
line) to skip writing the report.

## Writing a protocol

```python
config = ctkit.ProcessingConfig.for_dataset("tcga-kirc")
config = config.replace(clip_min=-150)        # a new protocol; the original is unchanged
config.to_yaml("my_protocol.yaml")

ctkit.Dataset("data/raw").process("my_protocol.yaml", out_dir="data/processed")
```

A protocol is plain data: print it, edit its fields, save it to YAML, and cite
it in a methods section. {meth}`~ctkit.ProcessingConfig.minimal` and
{meth}`~ctkit.ProcessingConfig.radiomics` are starting points for protocols of
your own.

## One image's record

{meth}`~ctkit.RadiologyImage.provenance` describes a single processed image:
its source and mask, the protocol, every step applied with its parameters, and
the shape, spacing and orientation that resulted. The values are plain, so the
record can be written next to the image as YAML or JSON:

```python
config = ctkit.ProcessingConfig.for_dataset("tcga-kirc", segment=False, dtype="int16")
processed = ctkit.RadiologyImage("case/imaging.nii.gz",
                                 mask="case/segmentation.nii.gz").process(config)
processed.save("case/processed.nii.gz", dtype=config.dtype)
yaml.safe_dump(processed.provenance(config), open("case/processed.yaml", "w"))
```

`ProcessingConfig.from_dict(record["config"])` rebuilds the protocol, so the
record is enough to make the same image again.

## Not segmenting twice

TotalSegmentator is the expensive step. With `segmentation_dir` set, its masks
are kept, one directory per series; set `reuse_segmentation=True` as well and a
later run reads them back instead of segmenting again. Masks are reused only
when they cover the same physical region as the image (TotalSegmentator may
store them in a different voxel order, which is handled); otherwise
TotalSegmentator runs as usual.
