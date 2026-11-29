"""Build the ctkit-processed TCGA, CPTAC and KiTS23 datasets.

Layout written::

    <out>/<ORGANIZATION>/<PROJECT>/            (kits23 has no PROJECT level)
        clinical.tsv                           patient-level clinical + demographic table
        series_manifest.csv                    one row per processed series
        qc_report.csv                          every series considered, pass/fail + reason
        ctkit.yaml                             project-level reproducibility record
        <PATIENT>/<SERIES>/
            image.nii.gz                       original image (DICOM -> NIfTI by ctkit)
            segmentation.nii.gz                1 = organ, 2 = tumor (when available)
            processed.nii.gz                   orient, clip, resample, standardize size
            processed_organ.nii.gz             ... + mask to organ (1 and 2) + crop
            processed_tumor.nii.gz             ... + mask to tumor (2) + crop
            ctkit.yaml                         per-series reproducibility record

Three resumable stages per project::

    python build_ctkit_dataset.py inventory tcga tcga-kirc
    python build_ctkit_dataset.py stage     tcga tcga-kirc --workers 24
    python build_ctkit_dataset.py finalize  tcga tcga-kirc --workers 24

``all`` runs the three in order. STUDY is omitted from the path: a
SeriesInstanceUID is globally unique, and the StudyInstanceUID is recorded in
the manifest and in each series' ctkit.yaml.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

# dcm2niix and TotalSegmentator live in this environment; ctkit finds them on the PATH.
TOOLS_BIN = "/home/jrich/.conda/envs/tcia_radiology_processing/bin"
os.environ["PATH"] = os.environ["PATH"] + os.pathsep + TOOLS_BIN

import ctkit  # noqa: E402
from ctkit import ProcessingConfig, QCCriteria, RadiologyImage  # noqa: E402
from ctkit import segmentation as seg  # noqa: E402
from ctkit.qc import check_series_metadata  # noqa: E402

RG = "/home/jrich/data/radiogenomics_apr26"
KITS = "/home/jrich/data/kits23"
OUT = {"tcga": f"{RG}/ctkit", "cptac": f"{RG}/ctkit", "kits23": f"{KITS}/ctkit"}
WORK = {"tcga": f"{RG}/ctkit_work", "cptac": f"{RG}/ctkit_work", "kits23": f"{KITS}/ctkit_work"}

PROJECTS = {
    "tcga": ["tcga-blca", "tcga-coad", "tcga-esca", "tcga-kich", "tcga-kirc", "tcga-kirp",
             "tcga-lihc", "tcga-luad", "tcga-lusc", "tcga-ov", "tcga-prad", "tcga-read",
             "tcga-stad", "tcga-ucec"],
    "cptac": ["cptac-aml", "cptac-ccrcc", "cptac-cm", "cptac-lscc", "cptac-luad", "cptac-pda"],
    "kits23": ["kits23"],
}

#: Organ masks with fewer voxels than this (at native resolution) mean the
#: organ is essentially outside the field of view: no segmented outputs.
MIN_ORGAN_VOXELS = 1000
SHAPE_PERCENTILE = 95.0
QC = QCCriteria()  # ctkit's default criteria

VARIANTS = {
    # name: (file, which mask labels, masked?)
    "processed": ("processed.nii.gz", None, False),
    "processed_organ": ("processed_organ.nii.gz", None, True),
    "processed_tumor": ("processed_tumor.nii.gz", 2, True),
}

logger = logging.getLogger("build")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def project_dir(org: str, project: str) -> str:
    return os.path.join(OUT[org], org) if org == "kits23" else os.path.join(OUT[org], org, project)


def work_dir(org: str, project: str) -> str:
    return os.path.join(WORK[org], project)


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def write_yaml(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        yaml.safe_dump(plain(data), handle, sort_keys=False, default_flow_style=None, width=100)
    os.replace(tmp, path)


def tool_version(command: list) -> str:
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=60)
        text = (out.stdout + out.stderr).strip().splitlines()
        return text[-1] if text else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def ctkit_commit() -> str:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(ctkit.__file__)))
    try:
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "ctkit"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted-changes" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def organs_for(project: str) -> list:
    if project == "kits23":
        return ["kidney_left", "kidney_right"]
    return list(ctkit.tcia_dataset_to_info[project].get("totalsegmentator_organs") or [])


def base_config(project: str, masked: bool) -> ProcessingConfig:
    """ctkit's curated protocol, with segmentation done beforehand (see stage)."""
    if project == "kits23":
        return ProcessingConfig(clip_min=-200, clip_max=300, mask=masked, dataset="kits23",
                                target_shape=None)
    return ProcessingConfig.for_dataset(project, masked=masked, segment=False)


def variant_config(project: str, variant: str, target_shape=None) -> ProcessingConfig:
    _, labels, masked = VARIANTS[variant]
    config = base_config(project, masked)
    # int16: CT is integer HU, and fractional HU from interpolation is noise
    # that makes float32 volumes ~4x larger on disk.
    overrides: dict = {"mask_labels": labels, "save_mask": False, "dtype": "int16"}
    if target_shape is not None:
        overrides["target_shape"] = tuple(int(v) for v in target_shape)
    return config.replace(**overrides)


def segmentation_config(project: str, tumor: bool) -> ProcessingConfig:
    """The segmentation step on its own, as a ctkit protocol."""
    organs = organs_for(project)
    return ProcessingConfig.minimal(
        segment=True, organs=organs,
        totalsegmentator_task=("total" if project == "kits23" else
                               ctkit.tcia_dataset_to_info[project].get("totalsegmentator_task", "total")),
        restrict_organs_to_tumor=True, reuse_segmentation=True, dataset=project,
    )


# ----------------------------------------------------------------------
# stage 1: inventory
# ----------------------------------------------------------------------
HEADER_TAGS = ["Modality", "SeriesInstanceUID", "StudyInstanceUID", "PatientID", "SeriesDescription",
               "StudyDescription", "StudyDate", "SeriesNumber", "SliceThickness", "ImageType",
               "ProtocolName", "Manufacturer", "ManufacturerModelName", "ConvolutionKernel",
               "BodyPartExamined", "ContrastBolusAgent", "PatientSex", "PatientAge", "KVP"]


def _read_series(series_dir: str) -> dict:
    import pydicom

    names = sorted(n for n in os.listdir(series_dir) if not n.startswith(".") and n != "LICENSE")
    row = {"dicom_dir": series_dir, "n_files": len(names)}
    for name in names:
        try:
            ds = pydicom.dcmread(os.path.join(series_dir, name), stop_before_pixels=True,
                                 specific_tags=HEADER_TAGS)
        except Exception:  # noqa: BLE001
            continue
        for tag in HEADER_TAGS:
            value = ds.get(tag)
            if value is not None and not isinstance(value, (str, int, float)):
                value = "\\".join(map(str, value)) if hasattr(value, "__iter__") else str(value)
            row[tag] = value
        break
    return row


def dicom_series_dirs(org: str, project: str) -> list:
    imaging = os.path.join(RG, org, project, "imaging")
    collection = project.upper()
    found = []
    for root in sorted(os.listdir(imaging)):
        base = os.path.join(imaging, root, collection)
        if not os.path.isdir(base):
            continue
        for patient in sorted(os.listdir(base)):
            for study in sorted(glob.glob(os.path.join(base, patient, "*"))):
                for series in sorted(glob.glob(os.path.join(study, "*"))):
                    if os.path.isdir(series):
                        found.append(series)
    return found


def cached_totalsegmentator(org: str, project: str) -> dict:
    """SeriesInstanceUID -> TotalSegmentator directory from the earlier pipeline."""
    cache = {}
    for case in glob.glob(os.path.join(RG, org, project, "imaging", "nifti", "*")):
        ts = os.path.join(case, "totalsegmentator")
        if not os.path.isdir(ts):
            continue
        for sidecar in glob.glob(os.path.join(case, "*.json")):
            uid = os.path.basename(sidecar)[: -len(".json")]
            if uid.count(".") > 4:
                cache.setdefault(uid, ts)
    return cache


def kits_cases() -> list:
    rows = []
    for case in sorted(glob.glob(os.path.join(KITS, "dataset", "case_*"))):
        image = os.path.join(case, "imaging.nii.gz")
        if not os.path.exists(image):
            continue
        name = os.path.basename(case)
        rows.append({"source_type": "kits_nifti", "image_path": image,
                     "gt_segmentation": os.path.join(case, "segmentation.nii.gz"),
                     "PatientID": name, "SeriesInstanceUID": "series_0", "Modality": "CT"})
    return rows


def inventory(org: str, project: str, threads: int = 32) -> pd.DataFrame:
    work = work_dir(org, project)
    os.makedirs(work, exist_ok=True)
    if org == "kits23":
        frame = pd.DataFrame(kits_cases())
        frame["qc_metadata_passed"] = True
        frame["qc_metadata_reason"] = ""
    else:
        dirs = dicom_series_dirs(org, project)
        logger.info("%s: %d series directories", project, len(dirs))
        with ThreadPoolExecutor(threads) as pool:
            rows = list(pool.map(_read_series, dirs))
        frame = pd.DataFrame(rows)
        frame["source_type"] = "tcia_dicom"
        frame = frame[frame["SeriesInstanceUID"].notna()]
        frame = frame.drop_duplicates("SeriesInstanceUID", keep="first")

        def meta_qc(path):
            result = check_series_metadata(path, QC)
            return result.passed, result.reason

        with ThreadPoolExecutor(threads) as pool:
            outcomes = list(pool.map(meta_qc, frame["dicom_dir"]))
        frame["qc_metadata_passed"] = [o[0] for o in outcomes]
        frame["qc_metadata_reason"] = [o[1] for o in outcomes]
        cache = cached_totalsegmentator(org, project)
        frame["ts_cache"] = frame["SeriesInstanceUID"].map(cache)
    frame.insert(0, "organization", org)
    frame.insert(1, "project", project)
    frame.to_csv(os.path.join(work, "inventory.csv"), index=False)
    passed = int(frame["qc_metadata_passed"].sum())
    logger.info("%s: %d series, %d pass metadata QC", project, len(frame), passed)
    return frame


# ----------------------------------------------------------------------
# stage 2: convert, QC, segment, measure
# ----------------------------------------------------------------------
def _worker_init(threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        os.environ[var] = str(threads)
    try:
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    except Exception:  # noqa: BLE001
        pass
    logging.basicConfig(level=logging.WARNING)


def series_rel(row: dict) -> str:
    return os.path.join(str(row["PatientID"]), str(row["SeriesInstanceUID"]))


def key(row: dict) -> str:
    """Unique per series: KiTS cases all share the series name ``series_0``."""
    return series_rel(row)


def kits_masks(gt_path: str, image: nib.Nifti1Image) -> nib.Nifti1Image:
    """KiTS labels (1 kidney, 2 tumor, 3 cyst) -> ctkit organ=1/tumor=2.

    Cysts count as kidney. Each kidney (a connected component of the kidney
    labels) is one organ, so ctkit's restrict-organs-to-tumor rule keeps only
    the kidney(s) bearing tumor, as it does for TotalSegmentator's
    kidney_left/kidney_right.
    """
    import scipy.ndimage as ndi

    gt = nib.load(gt_path)
    labels = np.asanyarray(gt.dataobj).astype(np.uint8)
    if not np.allclose(gt.affine, image.affine, atol=1e-4) or gt.shape != image.shape:
        raise ValueError("KiTS segmentation is not on the image grid")
    tumor = nib.Nifti1Image((labels == 2).astype(np.uint8), image.affine)
    kidney_any = labels > 0
    components, n = ndi.label(kidney_any)
    sizes = ndi.sum(kidney_any, components, index=range(1, n + 1))
    organs = {}
    for index in np.argsort(sizes)[::-1][:2] + 1:  # the two largest structures
        # The whole structure, tumor included, so the overlap test can find the
        # tumor in it; combine_organ_and_tumor relabels the tumor voxels 2.
        organs[f"kidney_component_{index}"] = nib.Nifti1Image(
            (components == index).astype(np.uint8), image.affine)
    organ = seg.combine_organ_masks(list(organs.values()))
    if not (labels == 2).any():
        tumor = None
    return seg.combine_organ_and_tumor(organ, tumor, restrict_organs_to_tumor=True,
                                       organ_components=organs)


def stage_one(task: dict) -> dict:
    row, org, project = task["row"], task["org"], task["project"]
    uid = str(row["SeriesInstanceUID"])
    record = {"SeriesInstanceUID": uid, "PatientID": row["PatientID"], "stage_ok": False}
    out_series = os.path.join(project_dir(org, project), series_rel(row))
    try:
        # -- load (DICOM -> NIfTI happens here, in ctkit) --------------------
        metadata = {k: v for k, v in row.items() if isinstance(v, (str, int, float)) and v == v}
        source = row["dicom_dir"] if row["source_type"] == "tcia_dicom" else row["image_path"]
        tumor = row.get("tumor_path") if isinstance(row.get("tumor_path"), str) else None
        try:
            image = RadiologyImage(source, mask=tumor, masked_roi=tumor is not None,
                                   series_id=uid, metadata=metadata)
        except Exception as error:  # noqa: BLE001 - unconvertible is a QC exclusion
            record.update(stage_ok=True, qc_passed=False,
                          qc_reason=f"could not convert/load: {str(error).strip().splitlines()[-1][:300]}")
            return record
        record["native_shape"] = list(image.shape)
        record["native_spacing"] = [round(v, 5) for v in image.spacing]
        record["native_orientation"] = image.orientation

        qc = image.check(QC)
        record["qc_passed"], record["qc_reason"] = qc.passed, qc.reason
        record["qc_stats"] = plain({k: v for k, v in qc.stats.items() if not isinstance(v, (list, dict))})
        if not qc.passed:
            record["stage_ok"] = True
            return record

        os.makedirs(out_series, exist_ok=True)
        nib.save(image.image, os.path.join(out_series, "image.nii.gz"))

        # -- segmentation -----------------------------------------------------
        organs = organs_for(project)
        record["segmentation_method"] = None
        if project == "kits23":
            mask = kits_masks(row["gt_segmentation"], image.image)
            image.mask = mask
            record["segmentation_method"] = "kits23 ground truth (kidney+cyst=1, tumor=2)"
        elif organs:
            ts_dir = os.path.join(work_dir(org, project), "totalsegmentator", uid)
            os.makedirs(ts_dir, exist_ok=True)
            cache = row.get("ts_cache") if isinstance(row.get("ts_cache"), str) else None
            reused = False
            # Copies, never symlinks: if ctkit refuses the cache and runs
            # TotalSegmentator, it must not write into the earlier pipeline's files.
            if cache and all(os.path.exists(os.path.join(cache, f"{o}.nii.gz")) for o in organs):
                for organ in organs:
                    shutil.copy2(os.path.join(cache, f"{organ}.nii.gz"), os.path.join(ts_dir, f"{organ}.nii.gz"))
                reused = True
            before = {o: os.path.getmtime(os.path.join(ts_dir, f"{o}.nii.gz"))
                      for o in organs if os.path.exists(os.path.join(ts_dir, f"{o}.nii.gz"))}
            config = segmentation_config(project, tumor is not None)
            image.segment(
                organs=organs, task=config.totalsegmentator_task,
                restrict_organs_to_tumor=True, remove_small_blobs=True, fill_holes=True,
                morphological_closing=True, device="cpu", output_dir=ts_dir, reuse_existing=True,
            )
            # Did it actually read the cache, or fall back to running TotalSegmentator?
            fresh = any(before.get(o) != os.path.getmtime(os.path.join(ts_dir, f"{o}.nii.gz"))
                        for o in organs if os.path.exists(os.path.join(ts_dir, f"{o}.nii.gz")))
            record["segmentation_method"] = (
                "TotalSegmentator (cached run of the earlier pipeline, reused by ctkit)"
                if reused and not fresh else "TotalSegmentator (run by ctkit)")
            record["totalsegmentator_dir"] = ts_dir
            record["totalsegmentator_cache"] = cache if reused and not fresh else None

        if image.mask is not None:
            mask_data = np.asanyarray(image.mask.dataobj)
            record["organ_voxels"] = int((mask_data == 1).sum() + (mask_data == 2).sum())
            record["tumor_voxels"] = int((mask_data == 2).sum())
            record["tumor_source"] = tumor or (row.get("gt_segmentation") if project == "kits23" else None)
            if record["organ_voxels"] >= MIN_ORGAN_VOXELS:
                nib.save(nib.Nifti1Image(mask_data.astype(np.uint8), image.affine),
                         os.path.join(out_series, "segmentation.nii.gz"))
                record["has_segmentation"] = True
            else:
                record["has_segmentation"] = False
                image.mask = None
        else:
            record["has_segmentation"] = False

        # -- shapes for the cohort-level target size ----------------------------
        record["shapes"] = {}
        for variant in VARIANTS:
            _, labels, masked = VARIANTS[variant]
            if masked and not record["has_segmentation"]:
                continue
            if variant == "processed_tumor" and not record.get("tumor_voxels"):
                continue
            probe = variant_config(project, variant).replace(standardize_size=False)
            record["shapes"][variant] = list(image.copy().process(probe).shape)
        record["stage_ok"] = True
    except Exception as error:  # noqa: BLE001
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()[-3000:]
    return record


def stage(org: str, project: str, workers: int, threads: int, limit: int = 0) -> None:
    work = work_dir(org, project)
    frame = pd.read_csv(os.path.join(work, "inventory.csv"), low_memory=False)
    frame = frame[frame["qc_metadata_passed"]]
    records_path = os.path.join(work, "stage_records.jsonl")
    done = set()
    if os.path.exists(records_path):
        with open(records_path) as handle:
            for line in handle:
                rec = json.loads(line)
                if rec.get("stage_ok"):
                    done.add(key(rec))
    tasks = [{"row": row, "org": org, "project": project}
             for row in frame.to_dict("records") if key(row) not in done]
    if limit:
        tasks = tasks[:limit]
    logger.info("%s: staging %d series (%d already done)", project, len(tasks), len(done))
    if not tasks:
        return
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(threads,)) as pool, \
            open(records_path, "a") as out:
        futures = [pool.submit(stage_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            rec = future.result()
            out.write(json.dumps(plain(rec)) + "\n")
            out.flush()
            if not rec.get("stage_ok"):
                logger.warning("%s failed: %s", rec["SeriesInstanceUID"], rec.get("error"))
            if index % 50 == 0 or index == len(futures):
                logger.info("%s: staged %d/%d", project, index, len(futures))


def load_stage_records(org: str, project: str) -> dict:
    records = {}
    with open(os.path.join(work_dir(org, project), "stage_records.jsonl")) as handle:
        for line in handle:
            rec = json.loads(line)
            # later lines win (a retried failure)
            if rec.get("stage_ok") or key(rec) not in records:
                records[key(rec)] = rec
    return records


# ----------------------------------------------------------------------
# stage 3: cohort target shapes, final processing, records
# ----------------------------------------------------------------------
def target_shapes(project: str, records: dict) -> dict:
    """Curated shape when ctkit has one for the collection, else the p95 shape."""
    shapes, provenance = {}, {}
    for variant in VARIANTS:
        _, _, masked = VARIANTS[variant]
        curated = base_config(project, masked).target_shape
        measured = [rec["shapes"][variant] for rec in records.values()
                    if rec.get("qc_passed") and variant in rec.get("shapes", {})]
        if not measured:
            continue
        if curated is not None and variant != "processed_tumor":
            shapes[variant] = list(curated)
            provenance[variant] = f"curated in ctkit for {project}"
        else:
            arr = np.array(measured)
            shapes[variant] = [int(np.percentile(arr[:, axis], SHAPE_PERCENTILE)) for axis in range(3)]
            provenance[variant] = (f"per-axis {SHAPE_PERCENTILE:g}th percentile of {len(measured)} "
                                   "series' shapes after the per-image steps (ctkit's rule)")
        fits = sum(all(s <= t for s, t in zip(m, shapes[variant])) for m in measured)
        provenance[variant] += f"; {fits}/{len(measured)} series fit without cropping"
    return {"shapes": shapes, "how": provenance}


def finalize_one(task: dict) -> dict:
    rec, org, project, shapes = task["rec"], task["org"], task["project"], task["shapes"]
    row = task["row"]
    out_series = os.path.join(project_dir(org, project), series_rel(row))
    image_path = os.path.join(out_series, "image.nii.gz")
    seg_path = os.path.join(out_series, "segmentation.nii.gz")
    has_seg = bool(rec.get("has_segmentation"))
    result = {"SeriesInstanceUID": rec["SeriesInstanceUID"], "key": key(rec), "outputs": {}}
    try:
        source = RadiologyImage(image_path, mask=seg_path if has_seg else None,
                                series_id=rec["SeriesInstanceUID"]).load()
        outputs = {}
        for variant, (filename, _, masked) in VARIANTS.items():
            if variant not in shapes or variant not in rec.get("shapes", {}):
                continue
            config = variant_config(project, variant, shapes[variant])
            processed = source.copy().process(config)
            processed.save(os.path.join(out_series, filename), save_mask=False, dtype=config.dtype)
            prov = processed.provenance(config)
            outputs[filename] = {
                "description": {
                    "processed": "orient, clip, resample, standardize size (no mask)",
                    "processed_organ": "orient, clip, resample, mask to organ+tumor (labels 1,2), "
                                       "crop to mask, standardize size",
                    "processed_tumor": "orient, clip, resample, mask to tumor (label 2), crop to "
                                       "mask, standardize size",
                }[variant],
                "input": {"image": "image.nii.gz",
                          "mask": "segmentation.nii.gz" if masked else
                          ("segmentation.nii.gz (carried along, not applied)" if has_seg else None)},
                "config": prov["config"],
                "steps": prov["steps"],
                "result": prov["result"],
            }
            result["outputs"][variant] = prov["result"]["shape"]

        series = {k: row.get(k) for k in (
            "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "StudyDate", "StudyDescription",
            "SeriesDescription", "SeriesNumber", "Modality", "Manufacturer", "ManufacturerModelName",
            "SliceThickness", "ConvolutionKernel", "BodyPartExamined", "PatientSex", "PatientAge")}
        source_info = {"type": row["source_type"]}
        if row["source_type"] == "tcia_dicom":
            source_info.update(dicom_dir=row["dicom_dir"], n_dicom_files=row.get("n_files"),
                               conversion="ctkit.dicom_to_nifti (dcm2niix -z y -f %j)")
        else:
            source_info.update(nifti=row["image_path"], note="KiTS23 NIfTI; loaded by ctkit as is")

        segmentation = None
        if has_seg:
            segmentation = {
                "file": "segmentation.nii.gz",
                "labels": {1: "organ (" + ", ".join(organs_for(project)) + ")", 2: "tumor"},
                "method": rec.get("segmentation_method"),
                "tumor_source": rec.get("tumor_source"),
                "organ_voxels": rec.get("organ_voxels"),
                "tumor_voxels": rec.get("tumor_voxels"),
            }
            if project != "kits23":
                segmentation["config"] = plain(segmentation_config(project, bool(rec.get("tumor_source"))).to_dict())
                segmentation["totalsegmentator_cache"] = rec.get("totalsegmentator_cache")

        record = {
            "ctkit_version": ctkit.__version__,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "organization": org,
            "project": None if org == "kits23" else project,
            "series": series,
            "source": source_info,
            "native": {"shape": rec.get("native_shape"), "spacing": rec.get("native_spacing"),
                       "orientation": rec.get("native_orientation")},
            "quality_control": {"criteria": plain(QC.__dict__), "passed": rec.get("qc_passed"),
                                "measurements": rec.get("qc_stats")},
            "segmentation": segmentation,
            "outputs": outputs,
            "reproduce": (
                "import ctkit, yaml\n"
                "record = yaml.safe_load(open('ctkit.yaml'))\n"
                "for name, out in record['outputs'].items():\n"
                "    config = ctkit.ProcessingConfig.from_dict(out['config'])\n"
                "    mask = 'segmentation.nii.gz' if record['segmentation'] else None\n"
                "    ctkit.RadiologyImage('image.nii.gz', mask=mask).process(config)"
                ".save(name, save_mask=False, dtype=config.dtype)\n"
            ),
        }
        write_yaml(os.path.join(out_series, "ctkit.yaml"), record)
        result["ok"] = True
    except Exception as error:  # noqa: BLE001
        result["ok"] = False
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()[-3000:]
    return result


def finalize(org: str, project: str, workers: int, threads: int) -> None:
    work = work_dir(org, project)
    inventory_frame = pd.read_csv(os.path.join(work, "inventory.csv"), low_memory=False)
    rows = {key(r): r for r in inventory_frame.to_dict("records")}
    records = load_stage_records(org, project)
    # Only series in the current inventory (a source can be dropped after staging).
    passed = {k: rec for k, rec in records.items()
              if k in rows and rec.get("stage_ok") and rec.get("qc_passed")}
    targets = target_shapes(project, passed)
    logger.info("%s target shapes: %s", project, targets["shapes"])

    tasks = [{"rec": rec, "row": rows[uid], "org": org, "project": project,
              "shapes": targets["shapes"]} for uid, rec in passed.items()]
    results = {}
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(threads,)) as pool:
        futures = [pool.submit(finalize_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            res = future.result()
            results[res["key"]] = res
            if not res["ok"]:
                logger.warning("%s finalize failed: %s", res["SeriesInstanceUID"], res["error"])
            if index % 100 == 0 or index == len(futures):
                logger.info("%s: finalized %d/%d", project, index, len(futures))

    write_tables(org, project, inventory_frame, records, results)
    write_project_record(org, project, inventory_frame, records, results, targets)
    write_clinical(org, project, inventory_frame, results)


def write_tables(org, project, inventory_frame, records, results) -> None:
    pdir = project_dir(org, project)
    qc_rows, manifest = [], []
    for row in inventory_frame.to_dict("records"):
        uid = str(row["SeriesInstanceUID"])
        rec = records.get(key(row), {})
        res = results.get(key(row), {})
        status, reason = "passed", ""
        if not row["qc_metadata_passed"]:
            status, reason = "failed_qc_metadata", row["qc_metadata_reason"]
        elif not rec:
            status, reason = "not_staged", ""
        elif not rec.get("stage_ok"):
            status, reason = "error", rec.get("error", "")
        elif not rec.get("qc_passed"):
            status, reason = "failed_qc_volume", rec.get("qc_reason", "")
        elif not res.get("ok"):
            status, reason = "error", res.get("error", "")
        qc_rows.append({
            "patient_id": row["PatientID"], "series_uid": uid, "study_uid": row.get("StudyInstanceUID"),
            "series_description": row.get("SeriesDescription"), "modality": row.get("Modality"),
            "source": row.get("dicom_dir") if row["source_type"] == "tcia_dicom" else row.get("image_path"),
            "status": status, "reason": reason,
        })
        if status != "passed":
            continue
        rel = series_rel(row)
        entry = {
            "patient_id": row["PatientID"], "study_uid": row.get("StudyInstanceUID"), "series_uid": uid,
            "series_dir": rel, "source_type": row["source_type"],
            "study_date": row.get("StudyDate"), "study_description": row.get("StudyDescription"),
            "series_description": row.get("SeriesDescription"), "series_number": row.get("SeriesNumber"),
            "manufacturer": row.get("Manufacturer"), "model": row.get("ManufacturerModelName"),
            "slice_thickness": row.get("SliceThickness"), "kernel": row.get("ConvolutionKernel"),
            "body_part": row.get("BodyPartExamined"), "contrast_agent": row.get("ContrastBolusAgent"),
            "patient_sex": row.get("PatientSex"), "patient_age": row.get("PatientAge"),
            "native_shape": "x".join(map(str, rec.get("native_shape") or [])),
            "native_spacing": "x".join(map(str, rec.get("native_spacing") or [])),
            "native_orientation": rec.get("native_orientation"),
            "has_segmentation": bool(rec.get("has_segmentation")),
            "has_tumor": bool(rec.get("has_segmentation") and rec.get("tumor_voxels")),
            "segmentation_method": rec.get("segmentation_method"),
            "organ_voxels": rec.get("organ_voxels"), "tumor_voxels": rec.get("tumor_voxels"),
        }
        for variant, (filename, _, _) in VARIANTS.items():
            shape = res.get("outputs", {}).get(variant)
            entry[variant] = os.path.join(rel, filename) if shape else None
        entry["image"] = os.path.join(rel, "image.nii.gz")
        entry["segmentation"] = os.path.join(rel, "segmentation.nii.gz") if rec.get("has_segmentation") else None
        manifest.append(entry)
    pd.DataFrame(qc_rows).to_csv(os.path.join(pdir, "qc_report.csv"), index=False)
    pd.DataFrame(manifest).to_csv(os.path.join(pdir, "series_manifest.csv"), index=False)


def write_project_record(org, project, inventory_frame, records, results, targets) -> None:
    pdir = project_dir(org, project)
    configs = {}
    for variant in VARIANTS:
        if variant in targets["shapes"]:
            configs[variant] = plain(variant_config(project, variant, targets["shapes"][variant]).to_dict())
    status = pd.read_csv(os.path.join(pdir, "qc_report.csv"))["status"].value_counts().to_dict()
    manifest = pd.read_csv(os.path.join(pdir, "series_manifest.csv"))
    record = {
        "ctkit_version": ctkit.__version__,
        "ctkit_commit": ctkit_commit(),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "organization": org,
        "project": None if org == "kits23" else project,
        "tools": {
            "python": sys.version.split()[0],
            "dcm2niix": tool_version(["dcm2niix", "--version"]),
            "TotalSegmentator": tool_version(["TotalSegmentator", "--version"]),
            "nibabel": nib.__version__,
        },
        "build_script": "build_ctkit_dataset.py (copied next to the organization folders)",
        "counts": {
            "series_found": int(len(inventory_frame)),
            "series_by_status": {str(k): int(v) for k, v in status.items()},
            "series_processed": int(len(manifest)),
            "patients_processed": int(manifest["patient_id"].nunique()) if len(manifest) else 0,
            "series_with_segmentation": int(manifest["has_segmentation"].sum()) if len(manifest) else 0,
            "series_with_tumor": int(manifest["has_tumor"].sum()) if len(manifest) else 0,
        },
        "pipeline": [
            "filter: ctkit QC (metadata: DICOM headers; volume: reconstructed image)",
            "nifti: ctkit.dicom_to_nifti -> image.nii.gz (original geometry and intensities)",
            "segmentation (where organs are defined): TotalSegmentator organs via ctkit "
            "RadiologyImage.segment (organ=1), tumor masks merged as 2, only tumor-bearing organs "
            "kept when a tumor mask exists -> segmentation.nii.gz on the original grid",
            "orient (RAS) -> clip -> resample -> [apply mask + crop to mask] -> standardize size",
        ],
        "quality_control": plain(QC.__dict__),
        "min_organ_voxels_for_segmented_outputs": MIN_ORGAN_VOXELS,
        "segmentation": (plain(segmentation_config(project, False).to_dict())
                         if organs_for(project) and project != "kits23" else
                         ("KiTS23 ground truth: kidney and cyst -> 1, tumor -> 2; only kidney(s) "
                          "bearing tumor kept" if project == "kits23" else None)),
        "target_shapes": targets["shapes"],
        "target_shapes_how": targets["how"],
        "configs": configs,
        "files_per_series": {
            "image.nii.gz": "original image, NIfTI",
            "segmentation.nii.gz": "1 organ, 2 tumor; original grid (only when an organ is in view)",
            **{VARIANTS[v][0]: v for v in configs},
            "ctkit.yaml": "per-series reproducibility record",
        },
        "reproduce": (
            "import ctkit, yaml\n"
            "record = yaml.safe_load(open('ctkit.yaml'))\n"
            "config = ctkit.ProcessingConfig.from_dict(record['configs']['processed_organ'])\n"
            "ctkit.RadiologyImage('<PATIENT>/<SERIES>/image.nii.gz',\n"
            "                     mask='<PATIENT>/<SERIES>/segmentation.nii.gz').process(config)\n"
        ),
    }
    write_yaml(os.path.join(pdir, "ctkit.yaml"), record)


# ----------------------------------------------------------------------
# clinical
# ----------------------------------------------------------------------
def _collapse(group: pd.DataFrame) -> pd.Series:
    out = {}
    for column in group.columns:
        values = [v for v in pd.unique(group[column].dropna()) if str(v) not in ("'--", "--", "")]
        out[column] = values[0] if len(values) == 1 else ("|".join(map(str, values)) if values else None)
    return pd.Series(out)


def write_clinical(org, project, inventory_frame, results) -> None:
    pdir = project_dir(org, project)
    manifest = pd.read_csv(os.path.join(pdir, "series_manifest.csv"))
    imaging_patients = sorted(inventory_frame["PatientID"].astype(str).unique())
    processed_counts = manifest.groupby("patient_id").size() if len(manifest) else pd.Series(dtype=int)

    if org == "kits23":
        cases = json.load(open(os.path.join(KITS, "dataset", "kits23.json")))
        clinical = pd.json_normalize(cases, sep=".").rename(columns={"case_id": "patient_id"})
        clinical = clinical.set_index("patient_id")
        frame = pd.DataFrame(index=pd.Index(imaging_patients, name="patient_id"))
        frame = frame.join(clinical, how="left")
    else:
        general = os.path.join(RG, org, f"{org}_general")
        gdc = pd.read_csv(os.path.join(general, f"clinical_{org}.tsv"), sep="\t", low_memory=False)
        gdc = gdc[gdc["cases.submitter_id"].isin(imaging_patients)]
        gdc = gdc.mask(gdc.astype(str).eq("'--"))
        # Keep the patient key even when no patient of this collection is in GDC.
        gdc = gdc[[c for c in gdc.columns if c == "cases.submitter_id" or gdc[c].notna().any()]]
        gdc_patient = gdc.groupby("cases.submitter_id").apply(_collapse, include_groups=False)
        gdc_patient.index.name = "patient_id"

        outcomes = pd.read_csv(os.path.join(RG, "tcga", "tcga_general", "clinical_tcga_and_cptac.tsv"),
                               sep="\t", low_memory=False).drop_duplicates("patient_id")
        outcomes = outcomes.set_index("patient_id")[["OS", "OS.time", "DSS", "DSS.time", "DFI",
                                                     "DFI.time", "PFI", "PFI.time"]]
        meta = pd.read_csv(os.path.join(general, "patient_metadata.csv")).drop_duplicates("patient_id")
        meta = meta.set_index("patient_id").add_prefix("site.")

        frame = pd.DataFrame(index=pd.Index(imaging_patients, name="patient_id"))
        frame = frame.join(meta, how="left").join(gdc_patient, how="left").join(
            outcomes.add_prefix("outcome."), how="left")

    # demographics recorded in the DICOM headers of the processed series
    if len(manifest):
        dicom = manifest.groupby("patient_id").agg(
            dicom_sex=("patient_sex", lambda s: "|".join(sorted(set(map(str, s.dropna())))) or None),
            dicom_age_at_first_scan=("patient_age", lambda s: sorted(map(str, s.dropna()))[0] if s.notna().any() else None),
        )
        frame = frame.join(dicom, how="left")
    frame.insert(0, "n_ctkit_series", processed_counts.reindex(frame.index).fillna(0).astype(int))
    frame.insert(0, "organization", org)
    if org != "kits23":
        frame.insert(1, "project", project)
    frame.to_csv(os.path.join(pdir, "clinical.tsv"), sep="\t")


# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["inventory", "stage", "finalize", "all"])
    parser.add_argument("org", choices=list(PROJECTS))
    parser.add_argument("projects", nargs="*", help="default: every project of the organization")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4, help="threads per worker")
    parser.add_argument("--limit", type=int, default=0, help="stage at most this many series (pilot)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("ctkit").setLevel(logging.WARNING)

    for project in args.projects or PROJECTS[args.org]:
        os.makedirs(project_dir(args.org, project), exist_ok=True)
        if args.command in ("inventory", "all"):
            inventory(args.org, project)
        if args.command in ("stage", "all"):
            stage(args.org, project, args.workers, args.threads, args.limit)
        if args.command in ("finalize", "all"):
            finalize(args.org, project, args.workers, args.threads)
    shutil.copy(os.path.abspath(__file__), os.path.join(OUT[args.org], "build_ctkit_dataset.py"))


if __name__ == "__main__":
    main()
