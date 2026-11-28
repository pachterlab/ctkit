"""Telling masks from images, several masks per case, DICOM masks, the report."""

from __future__ import annotations

import json
import logging
import os

import nibabel as nib
import numpy as np
import pytest

from ctkit import Dataset, ProcessingConfig, QCCriteria, RadiologyImage
from ctkit.masks import dicom_mask_kind, looks_like_mask, merge_masks

from .conftest import make_volume

LENIENT = QCCriteria(min_slices=10)
LIGHT = ProcessingConfig(segment=False, resample=False, standardize_size=False,
                         normalize=False, crop_to_content=False, mask=False)


def _split_masks(mask: nib.Nifti1Image) -> tuple:
    """The organ and the tumor of a fixture mask as two binary files."""
    data = np.asanyarray(mask.dataobj)
    organ = nib.Nifti1Image((data >= 1).astype(np.uint8), mask.affine)
    tumor = nib.Nifti1Image((data == 2).astype(np.uint8), mask.affine)
    return organ, tumor


class TestLooksLikeMask:
    def test_a_scan_is_not_a_mask(self, volume):
        image, _ = volume
        assert not looks_like_mask(image)

    def test_a_label_map_is_a_mask(self, volume):
        _, mask = volume
        assert looks_like_mask(mask)

    def test_integer_valued_floats_count(self, volume):
        _, mask = volume
        as_float = nib.Nifti1Image(np.asanyarray(mask.dataobj).astype(np.float32), mask.affine)
        assert looks_like_mask(as_float)

    def test_an_empty_volume_is_not_a_mask(self):
        assert not looks_like_mask(np.zeros((10, 10, 10), dtype=np.uint8))

    def test_many_labels_are_not_a_mask(self):
        data = np.arange(1000, dtype=np.int16).reshape(10, 10, 10)
        assert not looks_like_mask(data)

    def test_a_small_lesion_missed_by_the_sample_is_found(self):
        data = np.zeros((200, 200, 100), dtype=np.uint8)
        data[101, 101, 51] = 1  # off the sampling grid
        assert looks_like_mask(data)


class TestMaskLikeImages:
    def test_load_warns_and_flags(self, tmp_path, caplog):
        _, mask = make_volume()
        path = tmp_path / "oops.nii.gz"
        nib.save(mask, str(path))
        with caplog.at_level(logging.WARNING):
            image = RadiologyImage(str(path), lazy=True).load()
        assert image.metadata["image_looks_like_mask"] is True
        assert "looks like a segmentation mask" in caplog.text

    def test_warning_can_be_turned_off(self, tmp_path, caplog):
        _, mask = make_volume()
        path = tmp_path / "quiet.nii.gz"
        nib.save(mask, str(path))
        with caplog.at_level(logging.WARNING):
            image = RadiologyImage(str(path), lazy=True, warn_if_mask=False).load()
        assert "image_looks_like_mask" not in image.metadata
        assert "looks like a segmentation mask" not in caplog.text

    def test_quality_control_fails_it(self, tmp_path):
        data, mask = make_volume()
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        nib.save(mask, str(tmp_path / "scan_tumor.nii.gz"))  # a mask without a mask name

        dataset = Dataset.from_directory(str(tmp_path))
        assert sorted(dataset.series_ids) == ["scan", "scan_tumor"]
        kept = dataset.filter(LENIENT, progress=False)
        assert kept.series_ids == ["scan"]
        reason = kept.qc_report.set_index("series_id").loc["scan_tumor", "reason"]
        assert "looks like a segmentation mask" in reason

    def test_permissive_preset_keeps_it(self, tmp_path):
        _, mask = make_volume()
        nib.save(mask, str(tmp_path / "scan_tumor.nii.gz"))
        assert len(Dataset.from_directory(str(tmp_path)).filter("permissive", progress=False)) == 1


class TestAutoDetection:
    def test_flat_files(self, tmp_path):
        data, mask = make_volume()
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        nib.save(mask, str(tmp_path / "scan_tumor.nii.gz"))
        nib.save(data, str(tmp_path / "other.nii.gz"))

        dataset = Dataset.from_directory(str(tmp_path), mask_detection="auto")
        assert sorted(dataset.series_ids) == ["other", "scan"]
        assert dataset.get("scan").mask_source.endswith("scan_tumor.nii.gz")
        assert dataset.get("other").mask_source is None
        assert len(dataset.discovery["masks_by_content"]) == 1

    def test_case_directory_extra_file(self, tmp_path):
        data, mask = make_volume()
        case = tmp_path / "case_1"
        case.mkdir()
        nib.save(data, str(case / "imaging.nii.gz"))
        nib.save(mask, str(case / "kidney.nii.gz"))

        warned = Dataset.from_directory(str(tmp_path))
        assert warned[0].mask_source is None
        assert len(warned.discovery["ignored_files"]) == 1

        auto = Dataset.from_directory(str(tmp_path), mask_detection="auto")
        assert auto[0].mask_source.endswith("kidney.nii.gz")
        assert auto[0].has_mask

    def test_unpaired_mask_is_reported(self, tmp_path):
        data, mask = make_volume()
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        nib.save(mask, str(tmp_path / "orphan_mask.nii.gz"))
        dataset = Dataset.from_directory(str(tmp_path))
        assert dataset.series_ids == ["scan"]
        assert dataset.discovery["unpaired_masks"][0].endswith("orphan_mask.nii.gz")


class TestSeveralMasks:
    def test_case_directory_masks_are_merged(self, tmp_path, volume):
        data, mask = volume
        organ, tumor = _split_masks(mask)
        case = tmp_path / "case_1"
        case.mkdir()
        nib.save(data, str(case / "imaging.nii.gz"))
        nib.save(organ, str(case / "kidney_mask.nii.gz"))
        nib.save(tumor, str(case / "tumor_mask.nii.gz"))

        image = Dataset.from_directory(str(tmp_path))[0]
        assert isinstance(image.mask_source, list) and len(image.mask_source) == 2
        np.testing.assert_array_equal(image.mask_array, np.asanyarray(mask.dataobj))
        assert image.metadata["mask_labels"] == {1: "kidney_mask", 2: "tumor_mask"}

    def test_flat_files_with_several_masks(self, tmp_path, volume):
        data, mask = volume
        organ, tumor = _split_masks(mask)
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        nib.save(organ, str(tmp_path / "scan_seg_kidney.nii.gz"))
        nib.save(tumor, str(tmp_path / "scan_seg_tumor.nii.gz"))

        dataset = Dataset.from_directory(str(tmp_path))
        assert dataset.series_ids == ["scan"]
        assert dataset[0].labels == [1, 2]

    def test_patterns_use_every_match(self, tmp_path, volume):
        data, mask = volume
        organ, tumor = _split_masks(mask)
        case = tmp_path / "patient_1"
        case.mkdir()
        nib.save(data, str(case / "scan_CT.nii.gz"))
        nib.save(organ, str(case / "roi_a.nii.gz"))
        nib.save(tumor, str(case / "roi_b.nii.gz"))

        dataset = Dataset.from_directory(
            str(tmp_path), image_pattern="*_CT.nii.gz", mask_pattern="roi_*.nii.gz"
        )
        assert dataset[0].labels == [1, 2]

    def test_multi_label_masks_are_shifted_not_collided(self, volume):
        data, mask = volume
        merged, labels = merge_masks(
            [("first", mask, {}), ("second", mask, {})], reference=data
        )
        assert sorted(np.unique(np.asanyarray(merged.dataobj)).tolist()) == [0, 3, 4]
        assert labels == {1: "first: 1", 2: "first: 2", 3: "second: 1", 4: "second: 2"}

    def test_list_of_masks_in_memory_and_lazy(self, tmp_path, volume):
        data, mask = volume
        organ, tumor = _split_masks(mask)
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        image = RadiologyImage(str(tmp_path / "scan.nii.gz"), mask=[organ, tumor], lazy=True)
        assert image.labels == [1, 2]

    def test_metadata_column_takes_several_masks(self, tmp_path, volume):
        import pandas as pd

        data, mask = volume
        organ, tumor = _split_masks(mask)
        nib.save(data, str(tmp_path / "scan.nii.gz"))
        nib.save(organ, str(tmp_path / "a.nii.gz"))
        nib.save(tumor, str(tmp_path / "b.nii.gz"))
        pd.DataFrame([{"Image": "scan.nii.gz", "Mask": "a.nii.gz;b.nii.gz"}]).to_csv(
            tmp_path / "meta.csv", index=False
        )
        dataset = Dataset.from_metadata(str(tmp_path / "meta.csv"), root=str(tmp_path))
        assert dataset[0].labels == [1, 2]

    def test_merged_masks_survive_processing(self, tmp_path, volume):
        data, mask = volume
        organ, tumor = _split_masks(mask)
        case = tmp_path / "raw" / "case_1"
        case.mkdir(parents=True)
        nib.save(data, str(case / "imaging.nii.gz"))
        nib.save(organ, str(case / "kidney_mask.nii.gz"))
        nib.save(tumor, str(case / "tumor_mask.nii.gz"))

        out = tmp_path / "out"
        processed = Dataset.from_directory(str(tmp_path / "raw")).process(
            LIGHT, out_dir=str(out), progress=False
        )
        assert processed[0].labels == [1, 2]
        report = json.loads((out / "processing_report.json").read_text())
        assert report["input"]["series_with_several_masks"] == ["case_1"]
        assert report["output"]["merged_mask_labels"] == {"1: kidney_mask": 1, "2: tumor_mask": 1}


# ----------------------------------------------------------------------
# DICOM
# ----------------------------------------------------------------------
def _write_ct_series(directory, data: np.ndarray, spacing=(0.8, 0.8, 2.5)) -> list:
    """Write `data` (rows, columns, slices) as a CT series; return the datasets."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    os.makedirs(directory, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    datasets = []
    for index in range(data.shape[2]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality = "CT"
        ds.PatientID, ds.PatientName, ds.PatientBirthDate, ds.PatientSex = "P1", "Test^P", "", "O"
        ds.StudyID, ds.StudyDate, ds.StudyTime = "1", "20260101", "120000"
        ds.AccessionNumber, ds.ReferringPhysicianName = "", ""
        ds.SeriesNumber, ds.InstanceNumber = 1, index + 1
        ds.Manufacturer = "test"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, index * spacing[2]]
        ds.PixelSpacing = [spacing[0], spacing[1]]
        ds.SliceThickness = spacing[2]
        ds.Rows, ds.Columns = data.shape[0], data.shape[1]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = np.ascontiguousarray(data[:, :, index].astype(np.int16)).tobytes()
        ds.save_as(os.path.join(directory, f"slice_{index:03d}.dcm"), enforce_file_format=True)
        datasets.append(pydicom.dcmread(os.path.join(directory, f"slice_{index:03d}.dcm")))
    return datasets


def _write_seg(path, sources: list, labels: np.ndarray) -> None:
    """A binary DICOM SEG of `labels` (rows, columns, slices) == 1."""
    import highdicom as hd
    from pydicom.sr.codedict import codes
    from pydicom.uid import generate_uid

    description = hd.seg.SegmentDescription(
        segment_number=1,
        segment_label="tumor",
        segmented_property_category=codes.SCT.MorphologicallyAbnormalStructure,
        segmented_property_type=codes.SCT.Neoplasm,
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.MANUAL,
    )
    pixels = np.stack([labels[:, :, index] for index in range(labels.shape[2])]).astype(np.uint8)
    seg = hd.seg.Segmentation(
        source_images=sources,
        pixel_array=pixels,
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=[description],
        series_instance_uid=generate_uid(),
        series_number=2,
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer="test",
        manufacturer_model_name="test",
        software_versions="0",
        device_serial_number="0",
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seg.save_as(path)


def _write_rtstruct(path, sources: list, square: tuple, slices: range, spacing) -> None:
    """An RTSTRUCT with one ROI: a square (row0, row1, col0, col1) on `slices`."""
    from pydicom.dataset import Dataset as DicomDataset
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, RTStructureSetStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTStructureSetStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = RTStructureSetStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTSTRUCT"
    ds.StudyInstanceUID = sources[0].StudyInstanceUID
    ds.SeriesInstanceUID = generate_uid()

    series_ref = DicomDataset()
    series_ref.SeriesInstanceUID = sources[0].SeriesInstanceUID
    study_ref = DicomDataset()
    study_ref.RTReferencedSeriesSequence = Sequence([series_ref])
    frame_ref = DicomDataset()
    frame_ref.FrameOfReferenceUID = sources[0].FrameOfReferenceUID
    frame_ref.RTReferencedStudySequence = Sequence([study_ref])
    ds.ReferencedFrameOfReferenceSequence = Sequence([frame_ref])

    roi = DicomDataset()
    roi.ROINumber, roi.ROIName = 7, "lesion"
    ds.StructureSetROISequence = Sequence([roi])

    row0, row1, col0, col1 = square
    contours = []
    for index in slices:
        z = index * spacing[2]
        # DICOM x runs along columns, y along rows; corners at voxel centers.
        corners = [(col0, row0), (col1, row0), (col1, row1), (col0, row1)]
        contour = DicomDataset()
        contour.ContourGeometricType = "CLOSED_PLANAR"
        contour.NumberOfContourPoints = 4
        contour.ContourData = [
            value for col, row in corners for value in (col * spacing[0], row * spacing[1], z)
        ]
        contours.append(contour)
    roi_contour = DicomDataset()
    roi_contour.ReferencedROINumber = 7
    roi_contour.ContourSequence = Sequence(contours)
    ds.ROIContourSequence = Sequence([roi_contour])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


@pytest.fixture
def dicom_cohort(tmp_path):
    """case_1: CT + SEG in sibling folders; case_2: CT + RTSTRUCT."""
    rows, columns, slices, spacing = 32, 32, 12, (0.8, 0.8, 2.5)
    rng = np.random.default_rng(0)
    root = tmp_path / "dicom"

    ct = rng.normal(40, 10, (rows, columns, slices)) - 500
    tumor = np.zeros((rows, columns, slices), dtype=np.uint8)
    tumor[10:20, 12:22, 4:8] = 1
    sources = _write_ct_series(root / "case_1" / "ct", ct, spacing)
    _write_seg(str(root / "case_1" / "seg" / "seg.dcm"), sources, tumor)

    sources = _write_ct_series(root / "case_2" / "ct", ct, spacing)
    _write_rtstruct(str(root / "case_2" / "rt" / "rt.dcm"), sources, (10, 19, 12, 21), range(4, 8), spacing)
    return root, tumor


class TestDicomMasks:
    def test_modality_is_read(self, dicom_cohort):
        root, _ = dicom_cohort
        assert dicom_mask_kind(str(root / "case_1" / "seg")) == "SEG"
        assert dicom_mask_kind(str(root / "case_2" / "rt" / "rt.dcm")) == "RTSTRUCT"
        assert dicom_mask_kind(str(root / "case_1" / "ct")) is None

    def test_discovery_pairs_masks_with_their_series(self, dicom_cohort):
        root, _ = dicom_cohort
        dataset = Dataset.from_directory(str(root))
        assert dataset.series_ids == ["case_1", "case_2"]
        assert dataset.get("case_1").source.endswith("ct")
        assert dataset.get("case_1").mask_source.endswith("seg.dcm")
        assert dataset.get("case_2").mask_source.endswith("rt.dcm")
        assert len(dataset.discovery["dicom_masks"]) == 2

    def _voxel_count(self, image) -> int:
        return int(np.count_nonzero(image.mask_array))

    def test_seg_lands_on_the_image_grid(self, dicom_cohort):
        root, tumor = dicom_cohort
        image = Dataset.from_directory(str(root)).get("case_1")
        assert image.mask_array.shape == image.shape
        assert self._voxel_count(image) == int(tumor.sum())
        assert image.metadata["mask_labels"] == {1: "tumor"}
        canonical = image.copy().orient()
        assert np.count_nonzero(canonical.mask_array) == int(tumor.sum())

    def test_rtstruct_is_rasterized(self, dicom_cohort):
        root, tumor = dicom_cohort
        image = Dataset.from_directory(str(root)).get("case_2")
        assert image.mask_array.shape == image.shape
        assert self._voxel_count(image) == int(tumor.sum())
        assert image.metadata["mask_labels"] == {1: "lesion"}

    def test_seg_and_rtstruct_agree(self, dicom_cohort):
        root, _ = dicom_cohort
        dataset = Dataset.from_directory(str(root))
        np.testing.assert_array_equal(
            dataset.get("case_1").mask_array > 0, dataset.get("case_2").mask_array > 0
        )

    def test_mask_series_paired_by_uid_across_folders(self, tmp_path, dicom_cohort):
        """A flat download: every series its own folder, the SEG beside the CT."""
        import shutil

        root, _ = dicom_cohort
        flat = tmp_path / "flat"
        shutil.copytree(root / "case_1" / "ct", flat / "series_ct")
        shutil.copytree(root / "case_1" / "seg", flat / "series_seg")
        dataset = Dataset.from_directory(str(flat))
        assert dataset.series_ids == ["series_ct"]
        assert dataset[0].mask_source.endswith("seg.dcm")


# ----------------------------------------------------------------------
# the report
# ----------------------------------------------------------------------
class TestReport:
    def test_written_beside_the_outputs(self, cohort_dir, tmp_path):
        out = tmp_path / "out"
        Dataset.from_directory(str(cohort_dir)).filter(LENIENT, progress=False).process(
            LIGHT, out_dir=str(out), progress=False
        )
        text = (out / "processing_report.md").read_text()
        assert text.startswith("# ctkit processing report")
        for heading in ("## Summary", "## Input", "## Quality control", "## Processing",
                        "## Protocol", "## Output"):
            assert heading in text
        report = json.loads((out / "processing_report.json").read_text())
        assert report["quality_control"]["failed"] >= 1
        assert report["processing"]["succeeded"] == report["quality_control"]["passed"]
        assert report["protocol"]["config"]["clip_min"] == LIGHT.clip_min

    def test_failures_are_listed(self, cohort_dir, tmp_path):
        out = tmp_path / "out"
        dataset = Dataset.from_directory(str(cohort_dir))
        dataset.images[0].source = str(tmp_path / "missing.nii.gz")
        processed = dataset.process(LIGHT, out_dir=str(out), progress=False)

        assert len(processed.run_log["failures"]) == 1
        report = json.loads((out / "processing_report.json").read_text())
        assert report["processing"]["failed"] == 1
        assert report["processing"]["failures"][0]["series_id"] == dataset.images[0].series_id
        assert "failed during processing" in (out / "processing_report.md").read_text()

    def test_staged_run_reports_the_whole_protocol(self, cohort_dir, tmp_path):
        out = tmp_path / "out"
        config = LIGHT.replace(standardize_size=True)
        Dataset.from_directory(str(cohort_dir)).process(
            config, out_dir=str(out), progress=False, cache="disk"
        )
        report = json.loads((out / "processing_report.json").read_text())
        assert report["protocol"]["config"]["standardize_size"] is True
        assert report["protocol"]["config"]["target_shape"] is not None

    def test_mask_like_images_are_flagged(self, tmp_path):
        data, mask = make_volume()
        raw = tmp_path / "raw"
        raw.mkdir()
        nib.save(data, str(raw / "scan.nii.gz"))
        nib.save(mask, str(raw / "scan_tumor.nii.gz"))
        out = tmp_path / "out"
        Dataset.from_directory(str(raw)).process(
            LIGHT.replace(clip=False), out_dir=str(out), progress=False
        )
        report = json.loads((out / "processing_report.json").read_text())
        assert report["processing"]["images_that_look_like_masks"] == ["scan_tumor"]
        assert "look like segmentation masks" in (out / "processing_report.md").read_text()

    def test_can_be_switched_off(self, cohort_dir, tmp_path):
        out = tmp_path / "out"
        Dataset.from_directory(str(cohort_dir)).process(
            LIGHT, out_dir=str(out), progress=False, report=False
        )
        assert not (out / "processing_report.md").exists()
