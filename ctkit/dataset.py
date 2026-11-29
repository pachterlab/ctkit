"""The :class:`Dataset` class: a cohort of images processed with one protocol.

A dataset is lazy by default. It holds paths, not pixels, and loads one image
at a time, so a cohort that would never fit in memory can still be processed
in a single call::

    Dataset.from_directory("data/nifti") \\
        .filter() \\
        .process(config, out_dir="data/processed")

Two of the steps in the protocol need statistics pooled over the whole cohort
— the output shape (a percentile of the observed shapes) and dataset-level
z-scoring. :meth:`Dataset.process` resolves those automatically, making extra
passes over the data when it has to.
"""

from __future__ import annotations

import fnmatch
import glob
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional, Sequence, Union

import numpy as np

from .config import ProcessingConfig
from .image import Number, RadiologyImage, _copy_nifti
from .io import NIFTI_SUFFIXES, _looks_like_dicom, is_dicom_directory
from .qc import QCCriteria, QCResult, resolve_criteria
from .validation import (
    CacheMode,
    Integer,
    Interpolator,
    Labels,
    Layout,
    MaskDetection,
    NormalizationMethod,
    OutputFormat,
    OnError,
    PathArg,
    QCLevel,
    QCPreset,
    SliceMode,
    Spacing,
    validate_class,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: Filenames treated as "the image" when scanning a directory of case folders.
DEFAULT_IMAGE_NAMES = (
    "imaging.nii.gz", "imaging.nii", "image.nii.gz", "image.nii",
    "ct.nii.gz", "ct.nii", "volume.nii.gz",
)
#: Filenames treated as "the mask" for a case folder.
DEFAULT_MASK_NAMES = (
    "segmentation.nii.gz", "segmentation.nii", "mask.nii.gz", "mask.nii",
    "label.nii.gz", "labels.nii.gz", "seg.nii.gz",
)
MASK_SUFFIXES = ("_mask", "_seg", "_segmentation", "_label", "_labels")
_MASK_STEMS = frozenset(
    name.split(".")[0] for name in DEFAULT_MASK_NAMES
)


@validate_class
class Dataset:
    """A cohort: an ordered collection of :class:`RadiologyImage` objects.

    Parameters
    ----------
    images:
        Where the cohort comes from. A directory is scanned for the layouts
        :meth:`from_directory` recognizes, a ``.csv``/``.tsv`` is read as a
        metadata table, a glob is expanded, and a list of paths, arrays or
        images becomes exactly those series::

            Dataset("data/raw")
            Dataset("metadata.csv")
            Dataset("data/raw/*/imaging.nii.gz")
            Dataset(["a.nii.gz", "b.nii.gz"])

        Use :meth:`from_directory` directly when a layout needs explicit
        `image_pattern`/`mask_pattern` globs.
    name:
        Optional label used in log messages. Defaults to the directory name.
    lazy:
        Keep images unloaded until they are used. Leave this on for cohorts
        that do not fit in memory.
    """

    def __init__(
        self,
        images: Any,
        name: Optional[str] = None,
        lazy: bool = True,
        **kwargs: Any,
    ) -> None:
        discovery: dict = {}
        if isinstance(images, (str, os.PathLike)):
            discovered = self._from_source(str(images), name=name, **kwargs)
            images, name = discovered.images, name or discovered.name
            discovery = discovered.discovery
        elif isinstance(images, Dataset):
            images = list(images.images)
        elif not isinstance(images, (list, tuple, set, Iterator)):
            # A bare array or NIfTI image is one series, not an iterable of
            # slices, and a string would iterate into characters.
            images = [images]
        elif kwargs:
            images = [
                item if isinstance(item, RadiologyImage) else RadiologyImage(item, **kwargs)
                for item in images
            ]

        self.name: Optional[str] = name
        self.lazy = lazy
        self.images: list = [self._coerce(item, lazy) for item in images]
        #: Pass/fail table from the most recent :meth:`filter` call.
        self.qc_report: Optional[pd.DataFrame] = None
        #: Images dropped by the most recent :meth:`filter` call.
        self.rejected: list = []
        #: What directory discovery found besides the images: masks recognized
        #: by content or by DICOM Modality, masks no image claimed, files
        #: ignored. Carried into the processing report.
        self.discovery: dict = discovery
        #: Per-run record of the last :meth:`process` call (failures, timing).
        self.run_log: dict = {}

    @classmethod
    def _from_source(cls, source: str, name: Optional[str] = None, **kwargs: Any) -> "Dataset":
        """Discover a cohort from a path: a directory, a table, a glob, a file."""
        mask_detection = kwargs.pop("mask_detection", "warn")
        if mask_detection == "off":
            kwargs.setdefault("warn_if_mask", False)
        if os.path.isdir(source):
            if is_dicom_directory(source):  # one DICOM series, not a cohort
                return cls([RadiologyImage(source, **kwargs)], name=name)
            kwargs.pop("warn_if_mask", None)
            return cls.from_directory(
                source, name=name, mask_detection=mask_detection, **kwargs
            )
        if source.lower().endswith((".csv", ".tsv")):
            return cls.from_metadata(source, name=name)
        if any(character in source for character in "*?["):
            matches = sorted(glob.glob(source, recursive=True))
            if not matches:
                raise FileNotFoundError(f"No files match {source!r}")
            return cls.from_paths(matches, name=name, **kwargs)
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"No such file or directory: {source}. A Dataset can be built from "
                "a directory of cases, a metadata CSV, a glob, or a list of paths."
            )
        return cls([RadiologyImage(source, **kwargs)], name=name)

    @staticmethod
    def _coerce(item: Any, lazy: bool) -> RadiologyImage:
        if isinstance(item, RadiologyImage):
            return item
        if isinstance(item, (tuple, list)) and len(item) == 2:
            return RadiologyImage(item[0], mask=item[1], lazy=lazy)
        if isinstance(item, dict):
            return RadiologyImage(**item)
        return RadiologyImage(item, lazy=lazy)

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_directory(
        cls,
        root: str,
        image_pattern: Optional[str] = None,
        mask_pattern: Optional[str] = None,
        recursive: bool = True,
        name: Optional[str] = None,
        mask_detection: MaskDetection = "warn",
        **kwargs: Any,
    ) -> "Dataset":
        """Discover images, and the masks that go with them, under `root`.

        Three layouts are recognized automatically:

        * one directory per case holding ``imaging.nii.gz`` and (optionally)
          one or more masks — ``segmentation.nii.gz`` (the layout this package
          writes), ``mask.nii.gz``, or any file named ``*_mask``/``*_seg``/
          ``*_label``;
        * a flat directory of NIfTI files, where ``x_mask.nii.gz`` (or
          ``x_seg_tumor.nii.gz``, ...) is paired with ``x.nii.gz``;
        * DICOM series, one directory per case or per series. A series whose
          Modality is SEG or RTSTRUCT is a mask, never an image: it is paired
          with the series it references (by SeriesInstanceUID), or else with
          the image series in the same case directory.

        A case with several mask files gets all of them; they are merged into
        one label map when the image loads (see
        :func:`ctkit.masks.merge_masks`).

        `mask_detection` decides what happens to files whose name does not say
        whether they are a mask:

        * ``"warn"`` (the default): they are treated as images, and any image
          whose voxels look like a segmentation (a few non-negative integers)
          is reported with a warning when it loads — and failed by
          :meth:`filter`;
        * ``"auto"``: they are read during discovery, and the ones that look
          like a segmentation become masks of the image they sit with (same
          case directory, or the image whose name they start with);
        * ``"off"``: no voxel check at all.

        What discovery found besides the images — masks recognized by content
        or by DICOM Modality, masks no image claimed, files ignored — is kept
        on :attr:`discovery` and written into the processing report.

        `image_pattern` and `mask_pattern` are glob patterns (e.g.
        ``"*_CT.nii.gz"``) that override the automatic rules. Every mask the
        pattern matches beside an image is used.
        """
        if not os.path.isdir(root):
            raise NotADirectoryError(f"Not a directory: {root}")

        notes: dict = {
            "root": os.path.abspath(root),
            "mask_detection": mask_detection,
            "layout": None,
            "masks_by_content": [],
            "dicom_masks": [],
            "unpaired_masks": [],
            "ignored_files": [],
        }
        if image_pattern or mask_pattern:
            notes["layout"] = "patterns"
            pairs = _scan_with_patterns(root, image_pattern, mask_pattern, recursive, notes)
        else:
            notes["layout"] = "case directories"
            pairs = _scan_case_directories(root, mask_detection, notes)
            if not pairs:
                notes["layout"] = "flat files"
                pairs = _scan_flat_files(root, mask_detection, notes)
            if not pairs:
                notes["layout"] = "DICOM series"
                pairs = _scan_dicom_directories(root, notes)

        if not pairs:
            raise FileNotFoundError(
                f"No images found under {root}. Expected per-case directories "
                f"containing one of {DEFAULT_IMAGE_NAMES}, a flat directory of NIfTI "
                "files, or per-case DICOM directories. Pass image_pattern= to "
                "override."
            )

        _log_discovery(notes)
        if mask_detection == "off":
            kwargs.setdefault("warn_if_mask", False)
        images = [
            RadiologyImage(image, mask=mask, series_id=series_id, lazy=True, **kwargs)
            for series_id, image, mask in pairs
        ]
        notes["series"] = len(pairs)
        notes["series_with_mask"] = sum(1 for _, _, mask in pairs if mask is not None)
        notes["series_with_several_masks"] = [
            series_id for series_id, _, mask in pairs if isinstance(mask, list)
        ]
        dataset = cls(images, name=name or os.path.basename(os.path.abspath(root)))
        dataset.discovery = notes
        return dataset

    @classmethod
    def from_paths(
        cls,
        images: Sequence[Any],
        masks: Optional[Sequence[Any]] = None,
        series_ids: Optional[Sequence[str]] = None,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> "Dataset":
        """Build from explicit lists of images and (optionally) masks."""
        if masks is not None and len(masks) != len(images):
            raise ValueError(
                f"Got {len(images)} images but {len(masks)} masks; they must match."
            )
        if series_ids is not None and len(series_ids) != len(images):
            raise ValueError(
                f"Got {len(images)} images but {len(series_ids)} series_ids."
            )

        built = [
            RadiologyImage(
                image,
                mask=None if masks is None else masks[index],
                series_id=None if series_ids is None else series_ids[index],
                lazy=True,
                **kwargs,
            )
            for index, image in enumerate(images)
        ]
        return cls(built, name=name)

    @classmethod
    def from_metadata(
        cls,
        metadata,
        root: Optional[str] = None,
        image_column: str = "Image",
        mask_column: str = "Mask",
        series_id_column: str = "series_id",
        name: Optional[str] = None,
    ) -> "Dataset":
        """Build from a metadata table (a DataFrame or a path to a CSV).

        Several masks for one image go in the mask column separated by ``;``.
        Every column becomes part of each image's :attr:`RadiologyImage.metadata`,
        so acquisition parameters travel with the scan through the pipeline.
        """
        import pandas as pd

        frame = pd.read_csv(metadata) if isinstance(metadata, str) else metadata
        if image_column not in frame.columns:
            raise KeyError(
                f"Column {image_column!r} not in the metadata "
                f"(columns: {', '.join(map(str, frame.columns))})"
            )

        def resolve(value: Any) -> Optional[str]:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return None
            path = str(value)
            if root and not os.path.isabs(path):
                path = os.path.join(root, path)
            return path

        images = []
        for _, row in frame.iterrows():
            image_path = resolve(row[image_column])
            if image_path is None:
                continue
            mask_path: Any = resolve(row[mask_column]) if mask_column in frame.columns else None
            if isinstance(mask_path, str) and ";" in mask_path:
                # Several masks for one image, separated as manifest.csv writes them.
                mask_path = [resolve(part.strip()) for part in str(row[mask_column]).split(";") if part.strip()]
            images.append(
                RadiologyImage(
                    image_path,
                    mask=mask_path,
                    series_id=str(row[series_id_column]) if series_id_column in frame.columns else None,
                    metadata=row.to_dict(),
                    lazy=True,
                )
            )
        return cls(images, name=name)

    # ------------------------------------------------------------------
    # sequence protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self) -> Iterator[RadiologyImage]:
        return iter(self.images)

    def __getitem__(self, index):
        if isinstance(index, slice):
            sliced = Dataset(self.images[index], name=self.name, lazy=self.lazy)
            sliced.discovery = self.discovery
            return sliced
        return self.images[index]

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        with_masks = sum(1 for image in self.images if image.mask_source or image._mask is not None)
        return f"<Dataset{label} n={len(self)} with_masks={with_masks}>"

    @property
    def series_ids(self) -> list:
        return [image.series_id for image in self.images]

    def get(self, series_id: str) -> RadiologyImage:
        """Look up one image by series id."""
        for image in self.images:
            if image.series_id == series_id:
                return image
        raise KeyError(f"No series {series_id!r} in this dataset")

    # ------------------------------------------------------------------
    # quality control
    # ------------------------------------------------------------------
    def filter(
        self,
        criteria: Union[QCCriteria, QCPreset, None] = None,
        level: QCLevel = "all",
        progress: bool = True,
        keep_report: bool = True,
        **thresholds: Any,
    ) -> "Dataset":
        """Drop series that fail quality control, returning a new dataset.

        `criteria` is a :class:`QCCriteria`, or the name of a preset
        (``"default"``, ``"radiomics"``, ``"permissive"``). Individual
        thresholds can be given as keywords instead: ``filter(min_slices=25)``.

        `level` chooses which checks run: ``"metadata"`` reads no pixel data,
        so it is the cheap first pass over a cohort that still has its headers
        and metadata rows; ``"volume"`` checks the reconstructed volumes;
        ``"all"`` (the default) does both.

        The full pass/fail table, including the measurements taken for series
        that passed, is left on :attr:`qc_report` of the returned dataset (and
        of this one), so exclusions can be reported in a paper. The images that
        failed are kept on :attr:`rejected`, so they can be moved aside or
        deleted afterwards.
        """
        criteria = resolve_criteria(criteria, **thresholds)
        records, kept, rejected = [], [], []

        for image in _progress(self.images, "Quality control", progress):
            try:
                result = image.check(criteria, level=level)
            except Exception as error:  # noqa: BLE001 - unreadable is a failure
                result = QCResult(series_id=image.series_id).fail(f"failed to load: {error}")
            records.append(result.to_dict())
            if result.passed:
                kept.append(image)
            else:
                rejected.append(image)
                logger.info("Excluding %s: %s", image.series_id, result.reason)
            if self.lazy and image.source is not None:
                image.unload()

        report = _to_frame(records)
        filtered = Dataset(kept, name=self.name, lazy=self.lazy)
        filtered.discovery = self.discovery
        filtered.rejected = rejected
        self.rejected = rejected
        if keep_report:
            self.qc_report = report
            filtered.qc_report = report

        logger.info(
            "Quality control kept %d of %d series (%d excluded).",
            len(kept), len(self.images), len(self.images) - len(kept),
        )
        return filtered

    def check(
        self,
        criteria: Union[QCCriteria, QCPreset, None] = None,
        level: QCLevel = "all",
        progress: bool = True,
        **thresholds: Any,
    ):
        """Run quality control over the cohort without dropping anything.

        Returns the pass/fail table — every series, the outcome, the reason,
        and the measurements behind it — as a DataFrame. Use :meth:`filter`
        when you want the series that passed.
        """
        return self.filter(
            criteria, level=level, progress=progress, **thresholds
        ).qc_report

    # ------------------------------------------------------------------
    # processing steps, applied to every image
    # ------------------------------------------------------------------
    def orient(self, target: str = "RAS") -> "Dataset":
        """Reorient every image. See :meth:`RadiologyImage.orient`."""
        return self.apply("orient", target=target)

    def segment(
        self,
        organs: Optional[Sequence[str]] = None,
        task: str = "total",
        tumor_mask: Optional[Any] = None,
        restrict_organs_to_tumor: bool = True,
        fast: bool = False,
        remove_small_blobs: bool = True,
        fill_holes: bool = True,
        morphological_closing: bool = True,
        device: Optional[str] = None,
        output_dir: Optional[PathArg] = None,
        replace: bool = False,
    ) -> "Dataset":
        """Segment every image. See :meth:`RadiologyImage.segment`.

        `output_dir` keeps the TotalSegmentator files, one subdirectory per
        series, so that the series do not overwrite each other.
        """
        options: dict[str, Any] = dict(
            organs=organs,
            task=task,
            tumor_mask=tumor_mask,
            restrict_organs_to_tumor=restrict_organs_to_tumor,
            fast=fast,
            remove_small_blobs=remove_small_blobs,
            fill_holes=fill_holes,
            morphological_closing=morphological_closing,
            device=device,
            replace=replace,
        )
        if output_dir is None:
            return self.apply("segment", **options)

        root = os.fspath(output_dir)

        def segment_one(image: RadiologyImage) -> None:
            image.segment(
                output_dir=os.path.join(root, image.series_id or "image"), **options
            )

        return self.apply(segment_one)

    def clip(
        self,
        min_value: Optional[Number] = -200,
        max_value: Optional[Number] = 300,
    ) -> "Dataset":
        """Clamp every image to an intensity window. See :meth:`RadiologyImage.clip`."""
        return self.apply("clip", min_value=min_value, max_value=max_value)

    def resample(
        self,
        spacing: Spacing = (0.8, 0.8, 3.0),
        interpolator: Interpolator = "linear",
    ) -> "Dataset":
        """Resample every image. See :meth:`RadiologyImage.resample`."""
        return self.apply("resample", spacing=spacing, interpolator=interpolator)

    def select_slice(
        self,
        mode: SliceMode = "mask",
        index: Optional[Integer] = None,
        label: Optional[Labels] = None,
        keepdims: bool = False,
    ) -> "Dataset":
        """Reduce every volume to one slice. See :meth:`RadiologyImage.select_slice`."""
        return self.apply(
            "select_slice", mode=mode, index=index, label=label, keepdims=keepdims
        )

    def apply_mask(
        self,
        labels: Optional[Labels] = None,
        crop: bool = True,
        padding: Integer = 5,
        fill_value: Optional[Number] = None,
    ) -> "Dataset":
        """Mask and crop every image. See :meth:`RadiologyImage.apply_mask`."""
        return self.apply(
            "apply_mask", labels=labels, crop=crop, padding=padding, fill_value=fill_value
        )

    def crop_to_content(
        self, threshold: Optional[Number] = None, padding: Integer = 5
    ) -> "Dataset":
        """Crop every image to its content. See :meth:`RadiologyImage.crop_to_content`."""
        return self.apply("crop_to_content", threshold=threshold, padding=padding)

    def standardize_size(
        self,
        x: Optional[Integer] = None,
        y: Optional[Integer] = None,
        z: Optional[Integer] = None,
        fill_value: Optional[Number] = None,
        mask_fill_value: Number = 0,
    ) -> "Dataset":
        """Crop/pad every image to a fixed shape. See :meth:`RadiologyImage.standardize_size`.

        Unlike a protocol, this takes the shape you name; use
        :meth:`shape_percentile` to measure one from the cohort first.
        """
        return self.apply(
            "standardize_size",
            x=x,
            y=y,
            z=z,
            fill_value=fill_value,
            mask_fill_value=mask_fill_value,
        )

    def normalize(
        self,
        method: NormalizationMethod = "volume",
        mean: Optional[Number] = None,
        std: Optional[Number] = None,
        within_mask: bool = False,
    ) -> "Dataset":
        """Z-score every image. See :meth:`RadiologyImage.normalize`.

        ``method="dataset"`` needs `mean` and `std` pooled over the cohort;
        :meth:`intensity_statistics` measures them, and :meth:`process`
        resolves them for you.
        """
        return self.apply(
            "normalize", method=method, mean=mean, std=std, within_mask=within_mask
        )

    # ------------------------------------------------------------------
    # cohort statistics
    # ------------------------------------------------------------------
    def shape_percentile(self, percentile: Number = 95.0, progress: bool = True) -> tuple:
        """Per-axis percentile of the image shapes across the cohort.

        This is how a common output size is chosen: large enough to contain
        almost every ROI, small enough that the rare huge case is cropped
        rather than every case being padded to it.
        """
        shapes = []
        for image in _progress(self.images, f"Measuring shapes (p{percentile:g})", progress):
            data = image.array
            if data.size and np.all(data == data.flat[0]):
                logger.warning("%s is uniform; excluding it from the shape statistics.",
                               image.series_id)
            else:
                shapes.append(image.shape)
            if self.lazy and image.source is not None:
                image.unload()

        if not shapes:
            raise ValueError("No usable images to measure shapes from")

        n_axes = max(len(shape) for shape in shapes)
        padded = np.array([list(shape) + [1] * (n_axes - len(shape)) for shape in shapes])
        return tuple(int(np.percentile(padded[:, axis], percentile)) for axis in range(n_axes))

    def intensity_statistics(self, progress: bool = True) -> dict:
        """Mean and standard deviation pooled over every voxel in the cohort.

        Computed in one streaming pass with running sums, so it does not need
        the cohort in memory.
        """
        total = 0
        total_sum = 0.0
        total_square_sum = 0.0

        for image in _progress(self.images, "Pooling intensities", progress):
            data = np.asarray(image.array, dtype=np.float64)
            total += data.size
            total_sum += float(data.sum())
            total_square_sum += float(np.square(data).sum())
            if self.lazy and image.source is not None:
                image.unload()

        if total == 0:
            raise ValueError("No voxels to compute statistics from")

        mean = total_sum / total
        variance = max(total_square_sum / total - mean * mean, 0.0)
        return {"mean": mean, "std": float(np.sqrt(variance)), "n_voxels": total}

    def statistics(self, progress: bool = True):
        """Per-image summary statistics as a DataFrame."""
        records = []
        for image in _progress(self.images, "Summarizing", progress):
            records.append(image.statistics())
            if self.lazy and image.source is not None:
                image.unload()
        return _to_frame(records)

    def check_consistency(
        self,
        mean_tolerance: float = 100.0,
        std_fraction_tolerance: float = 0.15,
        progress: bool = True,
    ) -> list:
        """Flag images whose intensity distribution is unlike the rest.

        A series that survives every other check can still be wrong — a
        different contrast phase, a failed rescale, an inverted intensity
        scale. Comparing each volume against the cohort median catches those.
        """
        frame = self.statistics(progress=progress)
        if frame is None or len(frame) == 0:
            return []

        median_mean = float(np.median(frame["mean"]))
        median_std = float(np.median(frame["std"]))
        problems = []
        for _, row in frame.iterrows():
            if abs(row["mean"] - median_mean) > mean_tolerance:
                problems.append(
                    f"{row['series_id']}: mean {row['mean']:.1f} differs from the cohort "
                    f"median {median_mean:.1f}"
                )
            if abs(row["std"] - median_std) > std_fraction_tolerance * median_std:
                problems.append(
                    f"{row['series_id']}: std {row['std']:.1f} differs from the cohort "
                    f"median {median_std:.1f}"
                )

        if problems:
            logger.warning("Intensity consistency check found %d issues:", len(problems))
            for problem in problems:
                logger.warning("  %s", problem)
        else:
            logger.info("Intensity consistency check passed for all %d series.", len(frame))
        return problems

    # ------------------------------------------------------------------
    # processing
    # ------------------------------------------------------------------
    def resolve_config(
        self, config: ProcessingConfig, progress: bool = True
    ) -> ProcessingConfig:
        """Fill in the config fields that depend on the whole cohort.

        Resolves ``target_shape`` (from the shape percentile) and
        ``dataset_mean``/``dataset_std``, each measured at the point in the
        pipeline where the corresponding step runs.
        """
        resolved = config

        if config.standardize_size and config.target_shape is None:
            logger.info(
                "target_shape is unset: measuring the p%g shape across %d series.",
                config.shape_percentile, len(self),
            )
            probe = resolved.replace(standardize_size=False, normalize=False)
            shapes = self._processed_view(probe, progress=progress).shape_percentile(
                config.shape_percentile, progress=progress
            )
            target_shape = tuple((list(shapes) + [None, None, None])[:3])
            resolved = resolved.replace(target_shape=target_shape)
            logger.info("Resolved target_shape=%s", target_shape)

        if (config.normalize and config.normalization_method == "dataset"
                and config.dataset_mean is None):
            logger.info("Pooling cohort intensity statistics for dataset normalization.")
            probe = resolved.replace(normalize=False)
            stats = self._processed_view(probe, progress=progress).intensity_statistics(
                progress=progress
            )
            resolved = resolved.replace(
                dataset_mean=stats["mean"], dataset_std=stats["std"]
            )
            logger.info(
                "Resolved dataset_mean=%.4f dataset_std=%.4f", stats["mean"], stats["std"]
            )

        return resolved

    def _processed_view(self, config: ProcessingConfig, progress: bool = True) -> "Dataset":
        """A dataset of images processed with `config`, materialized on demand.

        Used for the measurement passes. The processed volumes are produced one
        at a time and released, never written to disk.
        """
        return _ProcessedView(self, config, progress=progress)

    @staticmethod
    def _split_config(config: ProcessingConfig):
        """Split a protocol into the part before the cohort-level steps and the rest.

        The expensive steps — segmentation above all — live in the first half.
        Running them once, caching the result, and applying only the second half
        afterwards keeps a cohort-level protocol to a single segmentation pass.
        """
        head = config.replace(standardize_size=False, normalize=False)
        tail = config.replace(
            orient=False,
            segment=False,
            clip=False,
            crop_to_content=False,
            resample=False,
            mask=False,
            dimensionality="3D",  # the slice, if any, was already selected
        )
        return head, tail

    def process(
        self,
        config: Optional[Any] = None,
        out_dir: Optional[PathArg] = None,
        workers: Integer = 1,
        progress: bool = True,
        layout: Layout = "case_dirs",
        skip_existing: bool = False,
        on_error: OnError = "warn",
        cache: CacheMode = "auto",
        cache_dir: Optional[PathArg] = None,
        report: bool = True,
        **overrides: Any,
    ) -> "Dataset":
        """Run the protocol over the cohort.

        Parameters
        ----------
        config:
            The protocol: a :class:`ProcessingConfig`, the name of a collection
            whose curated protocol to use, or a path to a saved YAML protocol.
            Defaults to :class:`ProcessingConfig` defaults.
        out_dir:
            Where to write the processed images. Only the final image (and its
            mask) is written — no intermediate files. When omitted, results
            are kept in memory and returned, which needs the whole cohort to
            fit in RAM.
        workers:
            Processes to run in parallel. Leave at 1 when segmenting on a
            single GPU.
        layout:
            ``"case_dirs"`` writes ``out_dir/<series_id>/imaging.nii.gz``;
            ``"flat"`` writes ``out_dir/<series_id>.nii.gz``.
        skip_existing:
            Skip series whose output already exists, so an interrupted run can
            be resumed.
        on_error:
            ``"warn"`` logs and continues to the next series, ``"raise"`` stops.
        cache:
            How to handle protocols with cohort-level steps, which need more
            than one look at the data. ``"auto"`` (the default) stages the
            expensive part of the pipeline in a temporary directory when the
            protocol segments, so TotalSegmentator runs once instead of three
            times; ``"disk"`` always stages; ``"none"`` recomputes instead,
            trading time for temporary disk. The staging directory is deleted
            before this returns either way.
        cache_dir:
            Where to stage. Defaults to the system temporary directory.
        report:
            When `out_dir` is given, also write ``processing_report.md`` (for
            people) and ``processing_report.json`` (for code) next to the
            outputs: what was found, what quality control excluded and why,
            which series failed and with what error, the protocol, and the
            shapes and spacings that came out. See :mod:`ctkit.report`.

        Returns
        -------
        Dataset
            The processed cohort. Backed by the written files when `out_dir`
            was given. Its :attr:`run_log` lists the series that failed.
        """
        config = ProcessingConfig.resolve(config, **overrides)
        config.validate()
        started = time.time()
        processed = self._process(
            config, out_dir, workers, progress, layout, skip_existing,
            on_error, cache, cache_dir,
        )
        finished = time.time()
        processed.run_log.update(
            started=started, finished=finished, workers=workers, layout=layout,
            skip_existing=skip_existing, out_dir=None if out_dir is None else str(out_dir),
        )
        if out_dir and report:
            from .report import write_processing_report

            write_processing_report(self, processed, str(out_dir))
        return processed

    def _process(
        self, config, out_dir, workers, progress, layout, skip_existing,
        on_error, cache, cache_dir,
    ) -> "Dataset":
        """:meth:`process` without the report; called again for each staged half."""

        if config.needs_dataset_pass:
            logger.info(
                "This protocol has cohort-level steps (%s), so the data is read more "
                "than once. Set target_shape/dataset_mean/dataset_std in the config to "
                "process in a single pass.",
                ", ".join(
                    step for step in ("standardize_size", "normalize")
                    if step in config.steps
                ),
            )
            staging = cache == "disk" or (cache == "auto" and config.segment)
            if staging:
                return self._process_staged(
                    config, out_dir, workers, progress, layout, skip_existing,
                    on_error, cache_dir,
                )
            config = self.resolve_config(config, progress=progress)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            config.to_yaml(os.path.join(out_dir, "processing_config.yaml"))

        failures: list = []
        if workers > 1 and out_dir:
            results = self._process_parallel(
                config, out_dir, workers, progress, layout, skip_existing, on_error,
                failures,
            )
        else:
            if workers > 1:
                logger.warning(
                    "workers>1 needs out_dir (results are passed back as files); "
                    "processing sequentially instead."
                )
            results = self._process_sequential(
                config, out_dir, progress, layout, skip_existing, on_error, failures
            )

        processed = Dataset(
            [item for item in results if item is not None],
            name=self.name,
            lazy=bool(out_dir),
        )
        processed.discovery = self.discovery
        processed.qc_report = self.qc_report
        processed.run_log = {
            "config": config,
            "attempted": len(self.images),
            "failures": failures,
            "skipped_existing": sum(
                1 for item in results
                if item is not None and item.metadata.get("_skipped_existing")
            ),
        }
        for item in results:
            if item is not None:
                item.metadata.pop("_skipped_existing", None)
        if out_dir:
            self._write_manifest(processed, out_dir)
        return processed

    def _process_staged(
        self, config, out_dir, workers, progress, layout, skip_existing,
        on_error, cache_dir,
    ) -> "Dataset":
        """Run a cohort-level protocol with one pass over the expensive steps.

        The pipeline is split in two. The first half — orientation,
        segmentation, clipping, resampling, masking — runs once into a
        temporary directory. The cohort statistics are then measured from that
        staged output, and only the cheap second half (crop/pad and z-scoring)
        is applied to produce the final files. The staging directory is removed
        before returning.
        """
        import shutil
        import tempfile

        head, tail = self._split_config(config)
        staging = tempfile.mkdtemp(prefix="ctkit_stage_", dir=cache_dir)
        logger.info(
            "Staging the per-image steps (%s) once in a temporary directory, so they "
            "are not repeated for each cohort-level measurement.",
            ", ".join(head.steps) or "none",
        )
        try:
            staged = self._process(
                head, staging, workers, progress, "case_dirs", False, on_error, "none", None,
            )
            # Measure on the staged images. `tail` has the per-image steps
            # switched off, so the probe passes over the staged data are
            # no-ops and nothing expensive is repeated.
            resolved_tail = staged.resolve_config(tail, progress=progress)
            resolved = config.replace(
                target_shape=resolved_tail.target_shape,
                dataset_mean=resolved_tail.dataset_mean,
                dataset_std=resolved_tail.dataset_std,
            )
            processed = staged._process(
                resolved_tail, out_dir, workers, progress, layout, skip_existing,
                on_error, "none", None,
            )
            # Report the protocol as a whole and every failure, from both halves.
            processed.discovery = self.discovery
            processed.qc_report = self.qc_report
            processed.run_log.update(
                config=resolved,
                attempted=len(self.images),
                failures=staged.run_log["failures"] + processed.run_log["failures"],
            )
            if out_dir:
                # Record the protocol as a whole, not just the half applied last.
                resolved.to_yaml(os.path.join(out_dir, "processing_config.yaml"))
            return processed
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _process_sequential(
        self, config, out_dir, progress, layout, skip_existing, on_error,
        failures: Optional[list] = None,
    ) -> list:
        results: list[Optional[RadiologyImage]] = []
        for image in _progress(self.images, "Processing", progress):
            try:
                results.append(
                    _process_one_image(image, config, out_dir, layout, skip_existing)
                )
            except Exception as error:  # noqa: BLE001 - one bad series must not stop a cohort
                if on_error == "raise":
                    raise
                logger.error("Failed to process %s: %s", image.series_id, error)
                if failures is not None:
                    failures.append(_failure(image.series_id, image.source, error))
                results.append(None)
            finally:
                if self.lazy and image.source is not None and out_dir:
                    image.unload()
        return results

    def _process_parallel(
        self, config, out_dir, workers, progress, layout, skip_existing, on_error,
        failures: Optional[list] = None,
    ) -> list:
        # Workers are handed a path and rebuild the image from it, so anything
        # that is not fully described by its path has to stay in this process.
        unpicklable = [
            image
            for image in self.images
            if image.source is None or isinstance(image, _DeferredProxy)
        ]
        if unpicklable:
            logger.warning(
                "%d images hold in-memory data or a deferred step and cannot be "
                "sent to worker processes; processing sequentially instead.",
                len(unpicklable),
            )
            return self._process_sequential(
                config, out_dir, progress, layout, skip_existing, on_error, failures
            )

        payloads = [
            {
                "source": str(image.source),
                "mask_source": image.mask_source,
                "warn_if_mask": image._warn_if_mask,
                "series_id": image.series_id,
                "metadata": image.metadata,
                "masked_roi": image._masked_roi,
                "config": config.to_dict(),
                "out_dir": out_dir,
                "layout": layout,
                "skip_existing": skip_existing,
            }
            for image in self.images
        ]

        results: list = [None] * len(payloads)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_payload, payload): index
                for index, payload in enumerate(payloads)
            }
            for future in _progress(
                as_completed(futures), "Processing", progress, total=len(futures)
            ):
                index = futures[future]
                try:
                    outcome = future.result()
                except Exception as error:  # noqa: BLE001
                    if on_error == "raise":
                        raise
                    logger.error(
                        "Failed to process %s: %s", payloads[index]["series_id"], error
                    )
                    if failures is not None:
                        failures.append(_failure(
                            payloads[index]["series_id"], payloads[index]["source"], error
                        ))
                    continue
                results[index] = RadiologyImage(
                    outcome["image_path"],
                    mask=outcome.get("mask_path"),
                    series_id=outcome["series_id"],
                    metadata=outcome.get("metadata") or {},
                    lazy=True,
                )
        return results

    def _write_manifest(self, processed: "Dataset", out_dir: str) -> None:
        records = []
        for image in processed:
            record = {"series_id": image.series_id, "image": image.source}
            if image.mask_source:
                record["mask"] = (
                    ";".join(image.mask_source) if isinstance(image.mask_source, list)
                    else image.mask_source
                )
            record.update(
                {key: value for key, value in image.metadata.items()
                 if not isinstance(value, (list, dict, np.ndarray))}
            )
            records.append(record)
        frame = _to_frame(records)
        if frame is not None:
            frame.to_csv(os.path.join(out_dir, "manifest.csv"), index=False)

    # ------------------------------------------------------------------
    # feature extraction
    # ------------------------------------------------------------------
    def radiomics(
        self,
        labels: Labels = (1, 2),
        params: Optional[Union[str, dict]] = None,
        out_csv: Optional[PathArg] = None,
        progress: bool = True,
        on_error: OnError = "warn",
    ):
        """Extract radiomic features for every series, as a DataFrame."""
        from .features import extract_features

        records = []
        for image in _progress(self.images, "Extracting features", progress):
            try:
                features = extract_features(image, labels=labels, params=params)
            except Exception as error:  # noqa: BLE001
                if on_error == "raise":
                    raise
                logger.error("Feature extraction failed for %s: %s", image.series_id, error)
                continue
            finally:
                if self.lazy and image.source is not None:
                    image.unload()
            records.append(features)

        frame = _to_frame(records)
        if out_csv and frame is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
            frame.to_csv(out_csv, index=False)
            logger.info("Wrote %d feature rows to %s", len(frame), out_csv)
        return frame

    # ------------------------------------------------------------------
    # misc
    # ------------------------------------------------------------------
    def apply(self, step: Union[str, Callable], *args: Any, **kwargs: Any) -> "Dataset":
        """Apply one processing step to every image, returning a new dataset.

        `step` is the name of a :class:`RadiologyImage` method (``"orient"``,
        ``"clip"``, ...) or a callable taking an image.

        For images backed by a path the step is *deferred*: it is recorded now
        and run as each image is read, so a cohort that does not fit in memory
        still works and repeated calls compose into a single pass. Images that
        are already in memory have nowhere to be re-read from, so the step is
        applied to them immediately, in place.
        """
        if not callable(step) and not callable(getattr(RadiologyImage, str(step), None)):
            raise AttributeError(
                f"{step!r} is not a RadiologyImage method. Available steps: "
                "orient, segment, clip, resample, select_slice, apply_mask, "
                "crop_to_content, standardize_size, normalize."
            )

        def run(image: RadiologyImage) -> None:
            if callable(step):
                step(image)
            else:
                getattr(image, step)(*args, **kwargs)

        images = [
            _DeferredProxy(image, run) if image.source is not None else _in_place(image, run)
            for image in self.images
        ]
        applied = Dataset(images, name=self.name, lazy=self.lazy)
        applied.qc_report = self.qc_report
        applied.discovery = self.discovery
        return applied

    def map(
        self, function: Callable[[RadiologyImage], Any], progress: bool = True
    ) -> list:
        """Apply `function` to each image, returning the results."""
        outputs = []
        for image in _progress(self.images, "Mapping", progress):
            outputs.append(function(image))
            if self.lazy and image.source is not None:
                image.unload()
        return outputs

    def save(
        self,
        out_dir: PathArg,
        layout: Layout = "case_dirs",
        output_format: OutputFormat = "nifti",
        compress: bool = True,
        progress: bool = True,
    ) -> "Dataset":
        """Write every image in the dataset to `out_dir`."""
        os.makedirs(out_dir, exist_ok=True)
        written = []
        for image in _progress(self.images, "Saving", progress):
            path = _output_path(image, out_dir, layout, output_format, compress)
            image.save(path, output_format=output_format, compress=compress)
            written.append(image)
        return Dataset(written, name=self.name, lazy=self.lazy)

    @property
    def metadata(self):
        """Per-image metadata as a DataFrame."""
        return _to_frame(
            [{"series_id": image.series_id, **image.metadata} for image in self.images]
        )


class _ProcessedView(Dataset):
    """A dataset whose images are processed with a config as they are read.

    Used for the measurement passes in :meth:`Dataset.resolve_config`. Nothing
    is cached: each access reprocesses, which trades compute for memory and
    keeps the promise that no intermediate files are written.
    """

    def __init__(self, source: Dataset, config: ProcessingConfig, progress: bool = True):
        self._source = source
        self._config = config
        self.name = source.name
        self.lazy = True
        self.qc_report = None
        self.rejected = []
        self.discovery = source.discovery
        self.run_log = {}
        self.images = [_ProcessedProxy(image, config) for image in source.images]


class _DeferredProxy(RadiologyImage):
    """A :class:`RadiologyImage` that runs `apply` the first time it loads.

    This is what lets a step be recorded against a cohort without reading it:
    the work happens when the image is next needed, and unloading throws it
    away again, so only one image is ever in memory.
    """

    def __init__(self, source_image: RadiologyImage, apply: Callable[[RadiologyImage], Any]):
        self._source_image = source_image
        self._apply = apply
        super().__init__(
            source_image.source if source_image.source is not None else np.zeros((1, 1, 1)),
            mask=(
                source_image.mask_source if source_image.mask_source is not None
                else source_image._mask_input
            ),
            series_id=source_image.series_id,
            metadata=dict(source_image.metadata),
            masked_roi=source_image._masked_roi,
            lazy=True,
            warn_if_mask=source_image._warn_if_mask,
        )
        # An in-memory source has no path to lazily read back from, so mark it
        # unloaded here and copy the pixels in load().
        self._image = None
        self._mask = None
        self._loaded = False

    def load(self) -> "RadiologyImage":
        if not self._loaded:
            source = self._source_image
            if source.source is not None and not isinstance(source, _DeferredProxy):
                super().load()
            else:
                # Read through the source itself, so a step it is deferring in
                # turn runs before this one. Its pixels are copied rather than
                # shared, so the chain does not mutate what it reads from.
                was_loaded = source._loaded
                source.load()
                self._image = _copy_nifti(source._image)
                self._mask = _copy_nifti(source._mask)
                self._loaded = True
                self.metadata.update(source.metadata)
                # Carry the provenance of the steps that ran before this one.
                self.history = list(source.history) + self.history
                if not was_loaded and source.source is not None:
                    source.unload()
            self._apply(self)
        return self

    def unload(self) -> "RadiologyImage":
        self._image = None
        self._mask = None
        self._loaded = False
        self.history = []
        return self


class _ProcessedProxy(_DeferredProxy):
    """A :class:`RadiologyImage` that runs a config the first time it loads."""

    def __init__(self, source_image: RadiologyImage, config: ProcessingConfig):
        self._config = config
        super().__init__(source_image, lambda image: image.process(config))


def _in_place(image: RadiologyImage, run: Callable[[RadiologyImage], Any]) -> RadiologyImage:
    """Run a step now, for an image that cannot be re-read from disk."""
    run(image)
    return image


# ----------------------------------------------------------------------
# worker entry points
# ----------------------------------------------------------------------
def _process_one_image(
    image: RadiologyImage,
    config: ProcessingConfig,
    out_dir: Optional[str],
    layout: str,
    skip_existing: bool,
) -> RadiologyImage:
    if out_dir is None:
        return image.copy().process(config)

    path = _output_path(image, out_dir, layout, config.output_format, config.compress)
    mask_path = _mask_output_path(path, layout)

    if skip_existing and os.path.exists(path):
        logger.debug("Skipping %s: %s already exists", image.series_id, path)
        return RadiologyImage(
            path,
            mask=mask_path if os.path.exists(mask_path) else None,
            series_id=image.series_id,
            metadata={**image.metadata, "_skipped_existing": True},
            lazy=True,
        )

    processed = image.copy().process(config)
    written = processed.save(
        path,
        mask_path=mask_path,
        output_format=config.output_format,
        compress=config.compress,
        save_mask=config.save_mask,
        dtype=config.dtype,
    )
    return RadiologyImage(
        written,
        mask=mask_path if os.path.exists(mask_path) else None,
        series_id=processed.series_id,
        metadata=processed.metadata,
        lazy=True,
    )


def _process_payload(payload: dict) -> dict:
    """Module-level worker so :class:`ProcessPoolExecutor` can pickle it."""
    config = ProcessingConfig.from_dict(payload["config"])
    image = RadiologyImage(
        payload["source"],
        mask=payload["mask_source"],
        series_id=payload["series_id"],
        metadata=payload["metadata"],
        masked_roi=payload["masked_roi"],
        lazy=True,
        warn_if_mask=payload.get("warn_if_mask", True),
    )
    processed = _process_one_image(
        image, config, payload["out_dir"], payload["layout"], payload["skip_existing"]
    )
    return {
        "series_id": processed.series_id,
        "image_path": processed.source,
        "mask_path": processed.mask_source,
        "metadata": {
            key: value for key, value in processed.metadata.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
    }


# ----------------------------------------------------------------------
# disposing of rejected series
# ----------------------------------------------------------------------
def files_of(image: RadiologyImage) -> list:
    """The files on disk that belong to `image`, as paths.

    A case directory named after the series (the layout this package writes,
    and the one TCIA conversions produce) counts as one unit, so its mask and
    any sidecar files travel with the image. Images that were never read from
    disk have no files.
    """
    if image.source is None:
        return []

    source = os.path.abspath(str(image.source))
    parent = os.path.dirname(source)
    if os.path.isdir(source):
        return [source]
    if image.series_id and os.path.basename(parent) == image.series_id:
        return [parent]

    paths = [source]
    if image.mask_source is not None:
        masks = image.mask_source if isinstance(image.mask_source, list) else [image.mask_source]
        paths.extend(os.path.abspath(str(mask)) for mask in masks)
    return paths


def discard(
    images: Iterable[RadiologyImage],
    destination: Optional[str] = None,
    delete: bool = False,
) -> list:
    """Move the files of `images` to `destination`, or delete them.

    This is the destructive half of quality control: once a series is excluded,
    its files are usually in the way. Moving is the reversible option; `delete`
    has to be asked for explicitly. Returns the paths acted on.
    """
    import shutil

    if delete == bool(destination):
        raise ValueError("discard() takes either a destination or delete=True")

    if destination:
        os.makedirs(destination, exist_ok=True)

    acted: list = []
    for image in images:
        for path in files_of(image):
            if not os.path.exists(path):
                continue
            if delete:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
            else:
                assert destination  # delete is False, so a destination was given
                target = os.path.join(destination, os.path.basename(path))
                if os.path.exists(target):
                    logger.warning("%s already exists; leaving %s in place.", target, path)
                    continue
                shutil.move(path, target)
            acted.append(path)

    logger.info(
        "%s %d paths from the series that failed quality control.",
        "Deleted" if delete else f"Moved to {destination}:", len(acted),
    )
    return acted


# ----------------------------------------------------------------------
# path helpers
# ----------------------------------------------------------------------
def _output_path(
    image: RadiologyImage,
    out_dir: str,
    layout: str,
    output_format: str,
    compress: bool,
) -> str:
    from .io import resolve_output_path

    series_id = image.series_id or "image"
    if layout == "case_dirs":
        base = os.path.join(out_dir, series_id, "imaging")
    else:
        base = os.path.join(out_dir, series_id)
    return resolve_output_path(base, output_format=output_format, compress=compress)


def _mask_output_path(image_path: str, layout: str = "flat") -> str:
    """Where the mask goes for a given image path.

    ``case_dirs`` writes ``<case>/segmentation.nii.gz`` next to
    ``<case>/imaging.nii.gz``, which is the layout
    :meth:`Dataset.from_directory` reads back; ``flat`` appends ``_mask``.
    """
    for extension in (".nii.gz", ".nii", ".npy"):
        if image_path.lower().endswith(extension):
            stem = image_path[: -len(extension)]
            if layout == "case_dirs":
                return os.path.join(os.path.dirname(stem), "segmentation") + extension
            return stem + "_mask" + extension
    return image_path + "_mask"


def _is_mask_name(name: str) -> bool:
    """Whether a filename says it holds a mask: ``segmentation``, ``x_seg``, ``x_mask_tumor``."""
    from .io import _strip_image_suffix

    stem = _strip_image_suffix(os.path.basename(name)).lower()
    if stem in _MASK_STEMS:
        return True
    return any(stem.endswith(suffix) or suffix + "_" in stem for suffix in MASK_SUFFIXES)


def _is_nifti(name: str) -> bool:
    return name.lower().endswith(NIFTI_SUFFIXES)


def _content_is_mask(path: str) -> bool:
    """Read `path` and decide from its voxels whether it is a mask."""
    from .io import load_spatial_image
    from .masks import looks_like_mask

    try:
        return looks_like_mask(load_spatial_image(path))
    except Exception as error:  # noqa: BLE001 - an unreadable file is left as it was
        logger.debug("Could not read %s to check whether it is a mask: %s", path, error)
        return False


def _as_mask_entry(paths: list) -> Any:
    """None, one path, or a list of paths, as :class:`RadiologyImage` takes them."""
    if not paths:
        return None
    return paths[0] if len(paths) == 1 else list(paths)


def _scan_case_directories(root: str, mode: str = "warn", notes: Optional[dict] = None) -> list:
    """``root/<series_id>/imaging.nii.gz`` plus any masks beside it."""
    from .masks import _could_be_dicom, dicom_mask_kind

    notes = notes if notes is not None else _empty_notes()
    pairs = []
    for entry in sorted(os.listdir(root)):
        case_dir = os.path.join(root, entry)
        if not os.path.isdir(case_dir):
            continue
        names = sorted(os.listdir(case_dir))
        image_name = next((name for name in DEFAULT_IMAGE_NAMES if name in names), None)
        if image_name is None:
            continue

        masks: list = []
        for name in names:
            path = os.path.join(case_dir, name)
            if name == image_name or not os.path.isfile(path):
                continue
            if _is_nifti(name):
                if _is_mask_name(name):
                    masks.append(path)
                elif mode == "auto" and _content_is_mask(path):
                    masks.append(path)
                    notes["masks_by_content"].append(path)
                else:
                    notes["ignored_files"].append(path)
            elif _could_be_dicom(path) and dicom_mask_kind(path):
                masks.append(path)
                notes["dicom_masks"].append(path)
        pairs.append((entry, os.path.join(case_dir, image_name), _as_mask_entry(masks)))
    return pairs


def _scan_flat_files(root: str, mode: str = "warn", notes: Optional[dict] = None) -> list:
    """A directory of NIfTI files, pairing ``x.nii.gz`` with ``x_mask.nii.gz`` and friends."""
    from .io import _strip_image_suffix

    notes = notes if notes is not None else _empty_notes()
    files = sorted(
        name for name in os.listdir(root)
        if _is_nifti(name) and os.path.isfile(os.path.join(root, name))
    )
    stems = {_strip_image_suffix(name): name for name in files}

    mask_stems = [stem for stem, name in stems.items() if _is_mask_name(name)]
    image_stems = [stem for stem in stems if stem not in mask_stems]
    if mode == "auto":
        by_content = [
            stem for stem in image_stems if _content_is_mask(os.path.join(root, stems[stem]))
        ]
        image_stems = [stem for stem in image_stems if stem not in by_content]
        mask_stems += by_content
        notes["masks_by_content"] += [os.path.join(root, stems[stem]) for stem in by_content]

    masks_of: dict = {stem: [] for stem in image_stems}
    for mask_stem in sorted(mask_stems):
        owner = _owner_by_prefix(mask_stem, image_stems)
        path = os.path.join(root, stems[mask_stem])
        if owner is None:
            notes["unpaired_masks"].append(path)
        else:
            masks_of[owner].append(path)

    return [
        (stem, os.path.join(root, stems[stem]), _as_mask_entry(masks_of[stem]))
        for stem in image_stems
    ]


def _owner_by_prefix(mask_stem: str, image_stems: Sequence[str]) -> Optional[str]:
    """The image a mask belongs to: the longest image name it starts with, then ``_``."""
    candidates = [stem for stem in image_stems if mask_stem.startswith(stem + "_")]
    return max(candidates, key=len) if candidates else None


def _scan_dicom_directories(root: str, notes: Optional[dict] = None) -> list:
    """DICOM series under ``root/<case>/...``, with SEG/RTSTRUCT series as masks.

    Every directory holding DICOM files is one series, classified by the
    Modality of its first file. A case directory with one image series uses
    that series; with several, the case directory itself (the loader then keeps
    the series with the most slices). A mask goes to the image series it
    references by SeriesInstanceUID, or else to the image in its own case
    directory.
    """
    from .masks import MASK_MODALITIES, dicom_header, dicom_mask_kind, referenced_series_uid

    notes = notes if notes is not None else _empty_notes()
    image_series: dict = {}  # case -> [(directory, uid)]
    mask_series: list = []  # (case, path, referenced uid)

    for entry in sorted(os.listdir(root)):
        case_dir = os.path.join(root, entry)
        if not os.path.isdir(case_dir):
            continue
        for directory, subdirectories, names in os.walk(case_dir):
            subdirectories.sort()
            files = [
                os.path.join(directory, name) for name in sorted(names)
                if name.lower().endswith((".dcm", ".ima"))
            ]
            if not files:
                extensionless = [
                    os.path.join(directory, name) for name in sorted(names)
                    if not name.startswith(".")
                ]
                if extensionless and _looks_like_dicom(extensionless[0]):
                    files = extensionless
            if not files:
                continue
            header = dicom_header(files[0], tags=["Modality", "SeriesInstanceUID"])
            modality = str(getattr(header, "Modality", "") or "").upper()
            if modality in MASK_MODALITIES:
                # A folder of masks may hold several SEG/RTSTRUCT instances.
                for path in files:
                    if len(files) == 1 or dicom_mask_kind(path):
                        mask_series.append((entry, path, referenced_series_uid(path)))
            else:
                uid = str(getattr(header, "SeriesInstanceUID", "") or "") or None
                image_series.setdefault(entry, []).append((directory, uid))

    cases: dict = {}
    by_uid: dict = {}
    for entry, series in image_series.items():
        image_path = series[0][0] if len(series) == 1 else os.path.join(root, entry)
        cases[entry] = (image_path, [])
        for _, uid in series:
            if uid:
                by_uid[uid] = entry

    for entry, path, referenced in mask_series:
        notes["dicom_masks"].append(path)
        owner = by_uid.get(referenced) if referenced else None
        if owner is None and entry in cases:
            owner = entry
        if owner is None:
            notes["unpaired_masks"].append(path)
        else:
            cases[owner][1].append(path)

    return [
        (entry, image_path, _as_mask_entry(masks))
        for entry, (image_path, masks) in sorted(cases.items())
    ]


def _scan_with_patterns(
    root: str,
    image_pattern: Optional[str],
    mask_pattern: Optional[str],
    recursive: bool,
    notes: Optional[dict] = None,
) -> list:
    from .io import _strip_image_suffix

    notes = notes if notes is not None else _empty_notes()
    matches, mask_matches = [], []
    walker = os.walk(root) if recursive else [(root, [], os.listdir(root))]
    for directory, _, names in walker:
        for name in sorted(names):
            path = os.path.join(directory, name)
            if image_pattern and fnmatch.fnmatch(name, image_pattern):
                matches.append(path)
            elif mask_pattern and fnmatch.fnmatch(name, mask_pattern):
                mask_matches.append(path)

    images_by_directory: dict[str, list[str]] = {}
    for path in matches:
        images_by_directory.setdefault(os.path.dirname(path), []).append(path)

    masks_of: dict = {path: [] for path in matches}
    for mask in sorted(mask_matches):
        siblings = images_by_directory.get(os.path.dirname(mask)) or []
        stems = {_strip_image_suffix(os.path.basename(path)): path for path in siblings}
        owner_stem = _owner_by_prefix(_strip_image_suffix(os.path.basename(mask)), list(stems))
        if owner_stem is not None:
            masks_of[stems[owner_stem]].append(mask)
        elif len(siblings) == 1:
            masks_of[siblings[0]].append(mask)
        else:
            notes["unpaired_masks"].append(mask)

    pairs = []
    for path in sorted(matches):
        directory = os.path.dirname(path)
        series_id = (
            os.path.basename(directory)
            if os.path.abspath(directory) != os.path.abspath(root)
            and len(images_by_directory[directory]) == 1
            else _strip_image_suffix(os.path.basename(path))
        )
        pairs.append((series_id, path, _as_mask_entry(masks_of[path])))
    return pairs


def _empty_notes() -> dict:
    return {
        "masks_by_content": [], "dicom_masks": [], "unpaired_masks": [], "ignored_files": [],
    }


def _log_discovery(notes: dict) -> None:
    """Say what discovery did with the files that were not plain images."""
    if notes["masks_by_content"]:
        logger.info(
            "Treating %d files as masks because their voxels look like a segmentation: %s",
            len(notes["masks_by_content"]), _shorten(notes["masks_by_content"]),
        )
    if notes["dicom_masks"]:
        logger.info("Found %d DICOM SEG/RTSTRUCT masks.", len(notes["dicom_masks"]))
    if notes["unpaired_masks"]:
        logger.warning(
            "%d masks could not be matched to an image and are not used: %s",
            len(notes["unpaired_masks"]), _shorten(notes["unpaired_masks"]),
        )
    if notes["ignored_files"]:
        hint = (
            "" if notes.get("mask_detection") == "auto"
            else " Pass mask_detection='auto' to treat the ones that look like masks as masks, "
                 "or mask_pattern= to name them."
        )
        logger.warning(
            "Ignored %d extra NIfTI files in case directories: %s.%s",
            len(notes["ignored_files"]), _shorten(notes["ignored_files"]), hint,
        )


def _shorten(paths: list, limit: int = 3) -> str:
    shown = ", ".join(os.path.basename(path) for path in paths[:limit])
    return shown + (f" and {len(paths) - limit} more" if len(paths) > limit else "")


# ----------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------
def _failure(series_id: Optional[str], source: Any, error: BaseException) -> dict:
    return {
        "series_id": series_id,
        "source": None if source is None else str(source),
        "error": f"{type(error).__name__}: {error}",
    }


def _progress(iterable, description: str, enabled: bool, total: Optional[int] = None):
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - tqdm is a dependency, but be safe
        return iterable
    return tqdm(iterable, desc=description, total=total)


def _to_frame(records: list):
    import pandas as pd

    return pd.DataFrame(records)
