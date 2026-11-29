"""Telling masks from images, reading DICOM masks, and combining several masks.

Three problems come up when a cohort is pointed at a directory rather than
handed over as explicit pairs:

* **A file's name is not always enough.** ``case1_tumor.nii.gz`` is a mask, but
  nothing in its name says so. :func:`looks_like_mask` looks at the voxels:
  a segmentation holds a handful of non-negative integers, an image does not.
* **DICOM masks are their own series.** A DICOM SEG or RTSTRUCT is stored next
  to the CT it annotates, and would otherwise be read as one more image.
  :func:`dicom_mask_kind` reads the Modality tag; :func:`load_mask` rasterizes
  either kind onto the voxel grid of the image it belongs to.
* **One case can have several mask files** (an organ and a tumor, one per
  structure). :func:`merge_masks` combines them into one label map and records
  which label came from which file.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Sequence, Union

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

#: DICOM modalities that hold a segmentation rather than an image.
MASK_MODALITIES = frozenset({"SEG", "RTSTRUCT"})

#: A volume with more distinct non-zero values than this is not taken for a mask.
MAX_MASK_LABELS = 20

#: Voxels inspected by :func:`looks_like_mask` before it decides.
_SAMPLE_VOXELS = 1_000_000


# ----------------------------------------------------------------------
# content-based detection
# ----------------------------------------------------------------------
def looks_like_mask(image: Any, max_labels: int = MAX_MASK_LABELS) -> bool:
    """True when `image` holds a few non-negative integers, as a label map does.

    A CT volume has negative Hounsfield units and thousands of distinct values;
    a segmentation has a zero background and a handful of labels. The check
    runs on a strided sample of the voxels, falling back to the whole volume
    only when the sample is all background, so it is cheap enough to run every
    time an image is loaded.

    An all-zero volume is not called a mask: it is an empty image, which quality
    control reports for what it is.
    """
    data = np.asanyarray(image.dataobj) if hasattr(image, "dataobj") else np.asanyarray(image)
    if data.size == 0 or not (np.issubdtype(data.dtype, np.number) or data.dtype == bool):
        return False  # empty, or not scalar voxels (RGB, object): not a label map
    sample = _sample(data)

    if not _is_label_like(sample, max_labels):
        return False
    if np.any(sample):
        return True
    # The sample missed whatever is in the volume (a small lesion): look at all of it.
    return bool(np.any(data)) and _is_label_like(data, max_labels)


def _is_label_like(values: np.ndarray, max_labels: int) -> bool:
    if values.dtype == bool:
        return True
    if np.issubdtype(values.dtype, np.complexfloating):
        return False
    if np.issubdtype(values.dtype, np.floating):
        if not np.all(np.isfinite(values)) or not np.all(values == np.round(values)):
            return False
    if values.min() < 0:
        return False
    return len(np.unique(values)) - 1 <= max_labels  # minus the background


def _sample(data: np.ndarray) -> np.ndarray:
    """A strided subset of about :data:`_SAMPLE_VOXELS` voxels."""
    if data.size <= _SAMPLE_VOXELS:
        return data
    step = int(np.ceil((data.size / _SAMPLE_VOXELS) ** (1.0 / data.ndim)))
    return data[tuple(slice(None, None, step) for _ in range(data.ndim))]


def mask_summary(image: Any) -> str:
    """``"4 distinct values: 0, 1, 2, 3"`` — what a log line or report should say."""
    data = np.asanyarray(image.dataobj) if hasattr(image, "dataobj") else np.asanyarray(image)
    values = np.unique(_sample(data))
    shown = ", ".join(f"{value:g}" for value in values[:8])
    more = ", ..." if len(values) > 8 else ""
    return f"{len(values)} distinct values: {shown}{more}"


# ----------------------------------------------------------------------
# DICOM masks
# ----------------------------------------------------------------------
def dicom_header(path: str, tags: Sequence[str] = ()) -> Any:
    """The header of `path`, or of the first readable DICOM file in it."""
    import pydicom

    for candidate in _dicom_files(path):
        try:
            return pydicom.dcmread(
                candidate, stop_before_pixels=True, specific_tags=list(tags) or None
            )
        except Exception:  # noqa: BLE001 - not every file in a series folder is DICOM
            continue
    return None


def dicom_mask_kind(path: Union[str, "os.PathLike[str]"]) -> Optional[str]:
    """``"SEG"`` or ``"RTSTRUCT"`` when `path` is a DICOM mask, else ``None``.

    `path` may be a single file or a directory; for a directory the first
    readable DICOM file decides.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        return None
    if os.path.isfile(path) and not _could_be_dicom(path):
        return None
    header = dicom_header(path, tags=["Modality"])
    modality = str(getattr(header, "Modality", "") or "").upper()
    return modality if modality in MASK_MODALITIES else None


def referenced_series_uid(path: str) -> Optional[str]:
    """The SeriesInstanceUID of the image series a DICOM SEG/RTSTRUCT annotates."""
    header = dicom_header(path)
    if header is None:
        return None
    for item in getattr(header, "ReferencedSeriesSequence", []) or []:  # SEG
        uid = getattr(item, "SeriesInstanceUID", None)
        if uid:
            return str(uid)
    for frame in getattr(header, "ReferencedFrameOfReferenceSequence", []) or []:  # RTSTRUCT
        for study in getattr(frame, "RTReferencedStudySequence", []) or []:
            for series in getattr(study, "RTReferencedSeriesSequence", []) or []:
                uid = getattr(series, "SeriesInstanceUID", None)
                if uid:
                    return str(uid)
    return None


def load_mask(
    source: Any,
    reference: Optional[nib.Nifti1Image] = None,
) -> tuple:
    """Load one mask, returning ``(label_map, {label: description})``.

    NIfTI, NumPy and in-memory masks are read as they are. A DICOM SEG or
    RTSTRUCT is rasterized onto the voxel grid of `reference` (the image the
    mask belongs to), which is required for those two.
    """
    from .io import load_image

    if isinstance(source, (str, os.PathLike)):
        kind = dicom_mask_kind(source)
        if kind is not None:
            if reference is None:
                raise ValueError(
                    f"{source} is a DICOM {kind}; it can only be read onto the grid "
                    "of the image it annotates, so load the image first."
                )
            if kind == "SEG":
                return load_dicom_seg(os.fspath(source), reference)
            return load_rtstruct(os.fspath(source), reference)
    loaded = load_image(source)
    return loaded, {}


def load_dicom_seg(path: str, reference: nib.Nifti1Image) -> tuple:
    """Read a DICOM SEG onto the grid of `reference`. Labels are segment numbers."""
    import highdicom as hd

    file = _single_mask_file(path, "SEG")
    segmentation = hd.seg.segread(file)
    names = {
        int(item.SegmentNumber): str(getattr(item, "SegmentLabel", f"segment {item.SegmentNumber}"))
        for item in segmentation.SegmentSequence
    }
    volume = segmentation.get_volume(combine_segments=True, relabel=False, dtype=np.uint16)
    label_map = volume.to_nibabel()
    data = np.asanyarray(label_map.dataobj)
    label_map = nib.Nifti1Image(data.astype(_label_dtype(data)), label_map.affine)
    return _onto(label_map, reference), names


def load_rtstruct(path: str, reference: nib.Nifti1Image) -> tuple:
    """Rasterize the closed planar contours of an RTSTRUCT onto `reference`.

    Each ROI gets its own label, numbered in the order the structure set lists
    them. Contours on the same slice are combined even-odd, so an inner contour
    cuts a hole in the outer one, as the standard intends.
    """
    import pydicom
    from matplotlib.path import Path as PolygonPath

    file = _single_mask_file(path, "RTSTRUCT")
    dataset = pydicom.dcmread(file)
    roi_names = {
        int(item.ROINumber): str(getattr(item, "ROIName", item.ROINumber))
        for item in getattr(dataset, "StructureSetROISequence", []) or []
    }

    shape = tuple(int(size) for size in reference.shape[:3])
    to_voxel = np.linalg.inv(reference.affine)
    lps_to_ras = np.array([-1.0, -1.0, 1.0])
    label_map = np.zeros(shape, dtype=np.uint16)
    names: dict = {}

    for label, roi in enumerate(getattr(dataset, "ROIContourSequence", []) or [], start=1):
        names[label] = roi_names.get(int(getattr(roi, "ReferencedROINumber", label)), str(label))
        region = np.zeros(shape, dtype=bool)
        for contour in getattr(roi, "ContourSequence", []) or []:
            if str(getattr(contour, "ContourGeometricType", "CLOSED_PLANAR")) != "CLOSED_PLANAR":
                continue
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3) * lps_to_ras
            if len(points) < 3:
                continue
            voxels = (to_voxel @ np.c_[points, np.ones(len(points))].T).T[:, :3]
            axis = int(np.argmin(np.ptp(voxels, axis=0)))  # the contour's slice axis
            index = int(round(float(voxels[:, axis].mean())))
            if not 0 <= index < shape[axis]:
                continue
            plane = [other for other in range(3) if other != axis]
            polygon = voxels[:, plane]
            low = np.maximum(np.floor(polygon.min(axis=0)).astype(int), 0)
            high = np.minimum(np.ceil(polygon.max(axis=0)).astype(int), [shape[plane[0]] - 1, shape[plane[1]] - 1])
            if np.any(high < low):
                continue
            first, second = np.meshgrid(
                np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1), indexing="ij"
            )
            points = np.c_[first.ravel(), second.ravel()].astype(float)
            inside = PolygonPath(polygon).contains_points(points) | _on_outline(points, polygon)
            inside = inside.reshape(first.shape)
            selector: list = [slice(None)] * 3
            selector[axis] = index
            selector[plane[0]] = slice(low[0], high[0] + 1)
            selector[plane[1]] = slice(low[1], high[1] + 1)
            region[tuple(selector)] ^= inside
        label_map[region] = label

    data = label_map.astype(_label_dtype(label_map))
    return nib.Nifti1Image(data, reference.affine), names


# ----------------------------------------------------------------------
# combining several masks
# ----------------------------------------------------------------------
def merge_masks(
    parts: Sequence[tuple],
    reference: Optional[nib.Nifti1Image] = None,
) -> tuple:
    """Combine several masks into one label map.

    `parts` is a sequence of ``(name, label_map, descriptions)`` as returned by
    :func:`load_mask`, with a name to report each by (usually its filename).
    Returns ``(label_map, {label: description})``.

    One mask is returned as it is. With several, labels are assigned in order
    so that no two files share one: a binary mask gets the next free label, and
    a multi-label mask keeps its labels shifted past the ones already used. Two
    binary files ``kidney`` and ``tumor`` therefore become labels 1 and 2. Where
    masks overlap, the later file wins.
    """
    if not parts:
        raise ValueError("merge_masks() needs at least one mask")

    if len(parts) == 1:
        name, label_map, descriptions = parts[0]
        values = np.unique(np.asanyarray(label_map.dataobj))
        return label_map, {
            int(value): descriptions.get(int(value), name)
            for value in values if value != 0
        }

    target = reference if reference is not None else parts[0][1]
    shape = tuple(target.shape[:3])
    merged = np.zeros(shape, dtype=np.int64)
    labels: dict = {}
    offset = 0
    for name, label_map, descriptions in parts:
        if tuple(label_map.shape[:3]) != shape or not np.allclose(
            label_map.affine, target.affine, atol=1e-3
        ):
            label_map = _onto(label_map, target)
        data = np.rint(np.asanyarray(label_map.dataobj)).astype(np.int64)
        values = [int(value) for value in np.unique(data) if value != 0]
        if not values:
            logger.warning("Mask %s is empty; it contributes no label.", name)
            continue
        overlap = int(np.count_nonzero((merged > 0) & (data > 0)))
        if overlap:
            logger.debug("Mask %s overlaps earlier masks in %d voxels; it takes precedence.",
                        name, overlap)
        if len(values) == 1 and not descriptions:
            offset += 1
            merged[data > 0] = offset
            labels[offset] = name
        else:
            for value in values:
                merged[data == value] = value + offset
                description = descriptions.get(value)
                labels[value + offset] = f"{name}: {description}" if description else f"{name}: {value}"
            offset += max(values)

    data = merged.astype(_label_dtype(merged))
    return nib.Nifti1Image(data, target.affine), labels


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _onto(mask: nib.Nifti1Image, reference: nib.Nifti1Image) -> nib.Nifti1Image:
    """Nearest-neighbor resample of `mask` onto the grid of `reference`."""
    import SimpleITK as sitk

    from .io import nifti_to_sitk, sitk_to_nifti

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(nifti_to_sitk(nib.Nifti1Image(
        np.zeros(reference.shape[:3], dtype=np.uint8), reference.affine
    )))
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    resampled = sitk_to_nifti(resampler.Execute(nifti_to_sitk(mask)))
    data = np.asanyarray(resampled.dataobj)
    return nib.Nifti1Image(data.astype(_label_dtype(data)), reference.affine)


def _on_outline(points: np.ndarray, polygon: np.ndarray, tolerance: float = 1e-3) -> np.ndarray:
    """Points lying on the polygon's outline, which count as inside (as in fillPoly)."""
    start = polygon
    edge = np.roll(polygon, -1, axis=0) - start
    length = np.maximum((edge ** 2).sum(axis=1), 1e-12)
    result = np.zeros(len(points), dtype=bool)
    chunk = max(1, 2_000_000 // max(len(polygon), 1))  # bound the points x edges arrays
    for begin in range(0, len(points), chunk):
        block = points[begin:begin + chunk]
        offset = block[:, None, :] - start[None, :, :]
        along = np.clip((offset * edge[None]).sum(axis=2) / length[None], 0.0, 1.0)
        gap = offset - along[..., None] * edge[None]
        result[begin:begin + chunk] = ((gap ** 2).sum(axis=2) <= tolerance ** 2).any(axis=1)
    return result


def _label_dtype(data: np.ndarray) -> np.dtype:
    top = int(data.max()) if data.size else 0
    return np.dtype(np.uint8) if top <= np.iinfo(np.uint8).max else np.dtype(np.uint16)


def _dicom_files(path: str) -> list:
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        for name in sorted(names):
            if name.startswith(".") or name == "LICENSE":
                continue
            files.append(os.path.join(root, name))
    return files


def _could_be_dicom(path: str) -> bool:
    if path.lower().endswith((".dcm", ".ima", ".dicom")):
        return True
    try:
        with open(path, "rb") as handle:
            handle.seek(128)
            return handle.read(4) == b"DICM"
    except OSError:
        return False


def _single_mask_file(path: str, kind: str) -> str:
    """The file holding the mask: `path` itself, or the one inside a folder."""
    if os.path.isfile(path):
        return path
    for candidate in _dicom_files(path):
        if dicom_mask_kind(candidate) == kind:
            return candidate
    raise FileNotFoundError(f"No DICOM {kind} file in {path}")
