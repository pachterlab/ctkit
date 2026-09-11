"""Build the patient label table for the TCGA-KIRC experiment.

Reads the TCGA clinical table and the MC3 mutation calls from the Genomic Data
Commons, and writes one row per patient with the targets the experiment screens:

    T_hi      pathologic T3-T4 vs T1-T2
    stage_hi  AJCC stage III-IV vs I-II
    dead3y    dead within 3 years vs alive with at least 3 years of follow-up
    VHL, PBRM1, ...   a non-silent mutation in that gene

A gene is `NaN` rather than 0 for a patient who was never sequenced, so that
"not mutated" and "not measured" are not conflated.

Grade (`grade_hi`) is not built here: it arrives on the series table, which is
where the imaging cohort is defined.

Usage
-----
    python labels.py --clinical clinical_tcga.tsv \\
                     --maf mc3.v0.2.8.PUBLIC.oncokb.maf.gz \\
                     --cohort series_cohort.csv --out patient_labels.csv
"""
from __future__ import annotations

import argparse
import gzip

import numpy as np
import pandas as pd

GENES = ["VHL", "PBRM1", "BAP1", "SETD2", "KDM5C", "MTOR"]

#: Variant classifications that do not change the protein, treated as not a hit.
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "IGR"}


def clinical_labels(clinical_tsv, patients):
    """Stage, T stage and 3-year survival for the cohort's patients."""
    c = pd.read_csv(clinical_tsv, sep="\t", low_memory=False)
    c = c[c["cases.submitter_id"].isin(patients)].drop_duplicates("cases.submitter_id")
    print("clinical rows", len(c))

    L = pd.DataFrame({"patient_id": c["cases.submitter_id"].values})
    L["T"] = c["diagnoses.ajcc_pathologic_t"].str.extract(r"T(\d)")[0].astype(float).values
    L["stage"] = c["diagnoses.ajcc_pathologic_stage"].str.extract(r"Stage (I+V?|IV)")[0].values
    L["N"] = c["diagnoses.ajcc_pathologic_n"].values
    L["M"] = c["diagnoses.ajcc_pathologic_m"].values
    L["vital"] = c["demographic.vital_status"].values
    L["d2d"] = pd.to_numeric(c["demographic.days_to_death"], errors="coerce").values
    L["d2f"] = pd.to_numeric(c["diagnoses.days_to_last_follow_up"], errors="coerce").values

    L["T_hi"] = (L["T"] >= 3).astype(float).where(L["T"].notna())
    L["stage_hi"] = L.stage.isin(["III", "IV"]).astype(float).where(L.stage.notna())

    # Dead within 3 years vs alive with at least 3 years of follow-up. Anyone
    # censored earlier than that is unknown, not alive.
    t = L.d2d.fillna(L.d2f)
    L["dead3y"] = np.where((L.vital == "Dead") & (L.d2d <= 3 * 365), 1.0,
                           np.where(t >= 3 * 365, 0.0, np.nan))
    return L


def mutation_labels(L, maf_gz, patients):
    """One column per gene: 1 hit, 0 sequenced and not hit, NaN not sequenced."""
    patients = set(patients)
    rows, sequenced = [], set()

    with gzip.open(maf_gz, "rt") as f:
        header = None
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = parts
                gi = header.index("Hugo_Symbol")
                bi = header.index("Tumor_Sample_Barcode")
                vi = header.index("Variant_Classification")
                continue
            patient = parts[bi][:12]
            if patient not in patients:
                continue
            sequenced.add(patient)
            if parts[gi] in GENES:
                rows.append((patient, parts[gi], parts[vi]))

    m = pd.DataFrame(rows, columns=["patient_id", "gene", "vc"])
    m = m[~m.vc.isin(SILENT)]
    print("cohort patients sequenced", len(sequenced))
    print("patients with any hit in the gene panel", m.patient_id.nunique())

    for gene in GENES:
        hit = set(m[m.gene == gene].patient_id)
        L[gene] = [1.0 if p in hit else (0.0 if p in sequenced else np.nan)
                   for p in L.patient_id]
    return L


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", required=True,
                        help="series-level cohort table, for the patient list")
    parser.add_argument("--clinical", required=True, help="GDC clinical TSV")
    parser.add_argument("--maf", required=True, help="MC3 MAF, gzipped")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cohort = pd.read_csv(args.cohort, low_memory=False)
    patients = cohort.patient_id.unique()
    print("patients", len(patients))

    L = clinical_labels(args.clinical, patients)
    L = mutation_labels(L, args.maf, patients)

    L.to_csv(args.out, index=False)
    print(L.describe().T[["count", "mean"]])
    print(L.stage.value_counts(dropna=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
