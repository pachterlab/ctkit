"""The processing report: what a run did, written for a person to read.

:meth:`ctkit.Dataset.process` writes two files next to its outputs whenever it
is given an ``out_dir``:

* ``processing_report.md``: a plain-text, Markdown-formatted account of the
  run. It covers what was found and how masks were recognized, what quality
  control excluded and why, which series failed and with what error, the
  protocol in words and as YAML, and the shapes and voxel spacings that came
  out. It reads fine in a terminal and renders on GitHub, and the counts can
  be lifted into a methods section.
* ``processing_report.json``: the same facts, for code.

:func:`build_report` returns the dictionary behind both files, and
:func:`render_markdown` turns it into text. Both work without writing anything.
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import platform
import sys
from typing import Any, Optional

import numpy as np

REPORT_MARKDOWN = "processing_report.md"
REPORT_JSON = "processing_report.json"

#: Series listed one by one before a table is cut short.
_LIST_LIMIT = 50


def write_processing_report(source: Any, processed: Any, out_dir: str) -> tuple:
    """Write ``processing_report.md`` and ``.json`` into `out_dir`.

    `source` is the dataset :meth:`~ctkit.Dataset.process` was called on and
    `processed` the dataset it returned. Returns the two paths written.
    """
    report = build_report(source, processed)
    os.makedirs(out_dir, exist_ok=True)
    markdown_path = os.path.join(out_dir, REPORT_MARKDOWN)
    json_path = os.path.join(out_dir, REPORT_JSON)
    with open(markdown_path, "w") as handle:
        handle.write(render_markdown(report))
    with open(json_path, "w") as handle:
        json.dump(report, handle, indent=2, default=_jsonable)
    return markdown_path, json_path


def build_report(source: Any, processed: Any) -> dict:
    """Collect everything the report says into one dictionary."""
    from . import __version__

    run = dict(processed.run_log or {})
    config = run.get("config")
    started, finished = run.get("started"), run.get("finished")

    return {
        "ctkit_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started": _timestamp(started),
        "finished": _timestamp(finished),
        "duration_seconds": None if started is None or finished is None else round(finished - started, 1),
        "command": " ".join(sys.argv) if _from_cli() else None,
        "input": _input_section(source),
        "quality_control": _qc_section(source.qc_report),
        "processing": _processing_section(source, processed, run),
        "protocol": {
            "description": config.describe() if config is not None else None,
            "config": config.to_dict() if config is not None else None,
        },
        "output": _output_section(processed, run),
    }


# ----------------------------------------------------------------------
# sections
# ----------------------------------------------------------------------
def _input_section(source: Any) -> dict:
    discovery = dict(getattr(source, "discovery", None) or {})
    images = list(source.images)
    if "series" in discovery:
        # Counted at discovery, before quality control dropped anything.
        series = discovery["series"]
        with_mask = discovery["series_with_mask"]
        multi = list(discovery["series_with_several_masks"])
    else:
        series = len(images)
        with_mask = sum(
            1 for image in images
            if image.mask_source is not None
            or getattr(image, "_mask_input", None) is not None
            or image._mask is not None
        )
        multi = [image.series_id for image in images if isinstance(image.mask_source, list)]
    return {
        "name": source.name,
        "root": discovery.get("root"),
        "layout": discovery.get("layout"),
        "mask_detection": discovery.get("mask_detection"),
        "series": series,
        "series_with_mask": with_mask,
        "series_with_several_masks": multi,
        "masks_recognized_by_content": discovery.get("masks_by_content", []),
        "dicom_masks": discovery.get("dicom_masks", []),
        "unpaired_masks": discovery.get("unpaired_masks", []),
        "ignored_files": discovery.get("ignored_files", []),
    }


def _qc_section(qc_report: Any) -> Optional[dict]:
    if qc_report is None or len(qc_report) == 0:
        return None
    failed = qc_report[~qc_report["passed"].astype(bool)]
    reasons: collections.Counter = collections.Counter()
    for text in failed["reason"].fillna(""):
        for reason in str(text).split("; "):
            if reason:
                reasons[_reason_kind(reason)] += 1
    return {
        "checked": int(len(qc_report)),
        "passed": int(len(qc_report) - len(failed)),
        "failed": int(len(failed)),
        "reasons": dict(reasons.most_common()),
        "failed_series": [
            {"series_id": row["series_id"], "reason": row["reason"]}
            for _, row in failed.iterrows()
        ],
    }


def _processing_section(source: Any, processed: Any, run: dict) -> dict:
    failures = list(run.get("failures") or [])
    mask_like = sorted(
        str(image.series_id) for image in processed.images
        if image.metadata.get("image_looks_like_mask")
    )
    return {
        "attempted": run.get("attempted", len(source.images)),
        "succeeded": len(processed.images),
        "failed": len(failures),
        "skipped_existing": run.get("skipped_existing", 0),
        "failures": failures,
        "images_that_look_like_masks": mask_like,
        "workers": run.get("workers"),
        "layout": run.get("layout"),
        "out_dir": os.path.abspath(run["out_dir"]) if run.get("out_dir") else None,
    }


def _output_section(processed: Any, run: dict) -> dict:
    """Shapes, spacings and mask labels of the written files, from their headers."""
    shapes: collections.Counter = collections.Counter()
    spacings: collections.Counter = collections.Counter()
    labels: collections.Counter = collections.Counter()
    with_mask = 0
    for image in processed.images:
        geometry = _header_geometry(image.source)
        if geometry is not None:
            shape, spacing = geometry
            shapes[_format_tuple(shape)] += 1
            if spacing is not None:
                spacings[_format_tuple(spacing, digits=3)] += 1
        if image.mask_source is not None:
            with_mask += 1
        for label, value in sorted((image.metadata.get("mask_labels") or {}).items()):
            labels[f"{label}: {value}"] += 1
    return {
        "series": len(processed.images),
        "series_with_mask": with_mask,
        "shapes": dict(shapes.most_common()),
        "spacings_mm": dict(spacings.most_common()),
        "merged_mask_labels": dict(labels.most_common()),
        "files": [
            name for name in ("processing_config.yaml", "manifest.csv", REPORT_MARKDOWN, REPORT_JSON)
        ],
    }


# ----------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------
def render_markdown(report: dict) -> str:
    """The report as Markdown, readable as plain text."""
    lines: list = ["# ctkit processing report", ""]
    duration = report["duration_seconds"]
    lines += [
        f"- **Run:** {report['started'] or 'unknown'}"
        + (f" ({_format_duration(duration)})" if duration is not None else ""),
        f"- **ctkit** {report['ctkit_version']}, Python {report['python']}, {report['platform']}",
    ]
    if report.get("command"):
        lines.append(f"- **Command:** `{report['command']}`")
    lines.append("")

    processing = report["processing"]
    qc = report["quality_control"]
    entered = report["input"]["series"]
    summary = f"{entered} series found; {processing['succeeded']} processed"
    if qc:
        summary += f"; quality control excluded {qc['failed']} before processing"
    if processing["failed"]:
        summary += f"; {processing['failed']} failed during processing"
    lines += ["## Summary", "", summary + ".", ""]
    warnings = _warnings(report)
    if warnings:
        lines += ["**Needs a look:**", ""] + [f"- {text}" for text in warnings] + [""]

    lines += _render_input(report["input"])
    lines += _render_qc(qc)
    lines += _render_processing(processing)
    lines += _render_protocol(report["protocol"])
    lines += _render_output(report["output"], processing)
    return "\n".join(lines).rstrip() + "\n"


def _warnings(report: dict) -> list:
    entered = report["input"]
    processing = report["processing"]
    warnings = []
    if processing["failed"]:
        warnings.append(f"{processing['failed']} series failed during processing (see Processing).")
    if processing["images_that_look_like_masks"]:
        warnings.append(
            f"{len(processing['images_that_look_like_masks'])} series were processed as images "
            "but their voxels look like segmentation masks: "
            + _inline(processing["images_that_look_like_masks"])
        )
    if entered["unpaired_masks"]:
        warnings.append(f"{len(entered['unpaired_masks'])} masks matched no image and were not used.")
    if entered["ignored_files"]:
        warnings.append(
            f"{len(entered['ignored_files'])} extra NIfTI files in case directories were ignored."
        )
    return warnings


def _render_input(entered: dict) -> list:
    lines = ["## Input", ""]
    rows = [
        ("Source", f"`{entered['root']}`" if entered["root"] else entered["name"] or "in memory"),
        ("Layout", entered["layout"] or "explicit list of images"),
        ("Series found", entered["series"]),
        ("Series with a mask", entered["series_with_mask"]),
        ("Series with several masks (merged)", len(entered["series_with_several_masks"])),
        ("DICOM SEG/RTSTRUCT masks", len(entered["dicom_masks"])),
        ("Masks recognized by their voxels", len(entered["masks_recognized_by_content"])),
        ("Mask detection", entered["mask_detection"] or "n/a"),
    ]
    lines += _table(("", ""), rows) + [""]
    for title, key in (
        ("Masks recognized by their voxels", "masks_recognized_by_content"),
        ("Masks matched to no image (not used)", "unpaired_masks"),
        ("Extra files ignored", "ignored_files"),
    ):
        if entered[key]:
            lines += [f"**{title}:**", ""] + _bullets(entered[key], root=entered["root"]) + [""]
    return lines


def _render_qc(qc: Optional[dict]) -> list:
    lines = ["## Quality control", ""]
    if qc is None:
        return lines + ["Not run on this dataset (call `filter()` before `process()` to include it).", ""]
    lines += [f"{qc['passed']} of {qc['checked']} series passed; {qc['failed']} were excluded.", ""]
    if qc["reasons"]:
        lines += _table(("Reason", "Series"), list(qc["reasons"].items())) + [""]
    if qc["failed_series"]:
        rows = [(item["series_id"], item["reason"]) for item in qc["failed_series"]]
        lines += ["Excluded series:", ""] + _table(("Series", "Reason"), rows, limit=_LIST_LIMIT) + [""]
    return lines


def _render_processing(processing: dict) -> list:
    lines = ["## Processing", ""]
    rows = [
        ("Attempted", processing["attempted"]),
        ("Succeeded", processing["succeeded"]),
        ("Failed", processing["failed"]),
        ("Skipped (output already existed)", processing["skipped_existing"]),
        ("Workers", processing["workers"]),
        ("Output layout", processing["layout"]),
        ("Output directory", f"`{processing['out_dir']}`" if processing["out_dir"] else "in memory"),
    ]
    lines += _table(("", ""), rows) + [""]
    if processing["failures"]:
        rows = [(item["series_id"], item["error"]) for item in processing["failures"]]
        lines += ["Failed series:", ""] + _table(("Series", "Error"), rows, limit=_LIST_LIMIT) + [""]
    if processing["images_that_look_like_masks"]:
        lines += [
            "Processed as images, but their voxels look like masks (a few non-negative "
            "integers). Rename them with a `_mask`/`_seg` suffix, pass `mask_pattern=`, or "
            "rediscover with `mask_detection='auto'`:",
            "",
        ] + _bullets(processing["images_that_look_like_masks"]) + [""]
    return lines


def _render_protocol(protocol: dict) -> list:
    lines = ["## Protocol", ""]
    if protocol["description"]:
        lines += [protocol["description"], ""]
    if protocol["config"]:
        import yaml

        lines += [
            "The full configuration, also saved as `processing_config.yaml`; pass that "
            "file to `process()` to reproduce this run:",
            "",
            "```yaml",
            yaml.safe_dump(_jsonable_tree(protocol["config"]), sort_keys=False).rstrip(),
            "```",
            "",
        ]
    return lines


def _render_output(output: dict, processing: dict) -> list:
    lines = ["## Output", ""]
    lines += [f"{output['series']} series written, {output['series_with_mask']} with a mask.", ""]
    if output["shapes"]:
        lines += _table(("Array shape", "Series"), list(output["shapes"].items()), limit=10) + [""]
    if output["spacings_mm"]:
        lines += _table(("Voxel spacing (mm)", "Series"), list(output["spacings_mm"].items()), limit=10) + [""]
    if output["merged_mask_labels"]:
        lines += [
            "Labels in merged masks (series with several mask files or DICOM masks):",
            "",
        ] + _table(("Label: source", "Series"), list(output["merged_mask_labels"].items()), limit=20) + [""]
    if processing["out_dir"]:
        lines += ["Files beside this report: " + ", ".join(f"`{name}`" for name in output["files"]), ""]
    return lines


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _table(header: tuple, rows: list, limit: Optional[int] = None) -> list:
    shown = rows if limit is None else rows[:limit]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in shown:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    if limit is not None and len(rows) > limit:
        lines.append(f"| ... and {len(rows) - limit} more (see processing_report.json) |" + " |" * (len(header) - 1))
    return lines


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _bullets(items: list, root: Optional[str] = None) -> list:
    shown = [f"- `{_relative(item, root)}`" for item in items[:_LIST_LIMIT]]
    if len(items) > _LIST_LIMIT:
        shown.append(f"- ... and {len(items) - _LIST_LIMIT} more (see processing_report.json)")
    return shown


def _inline(items: list, limit: int = 5) -> str:
    text = ", ".join(str(item) for item in items[:limit])
    return text + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _relative(path: Any, root: Optional[str]) -> str:
    text = str(path)
    if root and os.path.isabs(text):
        try:
            return os.path.relpath(text, root)
        except ValueError:
            return text
    return text


def _reason_kind(reason: str) -> str:
    """Group QC reasons that differ only in their numbers ("only 12 slices (< 25)")."""
    import re

    return re.sub(r"\(.*?\)", "", re.sub(r"\d+(\.\d+)?", "N", reason)).strip(" —-")


def _header_geometry(source: Any) -> Optional[tuple]:
    if source is None:
        return None
    path = str(source)
    try:
        if path.lower().endswith(".npy"):
            return tuple(np.load(path, mmap_mode="r").shape), None
        from .io import load_spatial_image

        image = load_spatial_image(path)
        shape = tuple(int(size) for size in image.shape)
        return shape, tuple(float(zoom) for zoom in image.header.get_zooms()[: len(shape)])
    except Exception:  # noqa: BLE001 - the report should never fail a run
        return None


def _format_tuple(values: tuple, digits: Optional[int] = None) -> str:
    if digits is None:
        return " x ".join(str(value) for value in values)
    return " x ".join(f"{round(value, digits):g}" for value in values)


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min {seconds} s"


def _timestamp(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    return datetime.datetime.fromtimestamp(value).astimezone().isoformat(timespec="seconds")


def _from_cli() -> bool:
    return bool(sys.argv) and os.path.basename(sys.argv[0]) in ("ctkit", "ctkit.exe")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def _jsonable_tree(value: Any) -> Any:
    """Plain Python containers, so YAML does not tag tuples or NumPy scalars."""
    if isinstance(value, dict):
        return {str(key): _jsonable_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable_tree(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
