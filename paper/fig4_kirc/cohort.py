"""Cohort construction for the TCGA-KIRC experiment: draws, screening, scoring.

The design mirrors the simulation behind Figure 3, on real archival CT.

    scanner : GE vs non-GE (Siemens/Philips), assigned once per patient
    train   : an allocation in which manufacturer predicts the target for ~83%
              of patients
    internal: held-out patients under the SAME allocation, which is what a
              random split of a confounded study gives you
    external: patients in which manufacturer and target are independent by
              construction

Everything is split by patient, so a patient never straddles the confound and no
patient contributes series to more than one split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEEDS = 15      # random draws of the confounded cohort
CONF = 0.84     # target rate at which manufacturer predicts the label in training
EXT = 8         # patients per (manufacturer, label) cell in the external split

#: Targets screened on this cohort. The confounded design is run for the three
#: the network could learn at all under ordinary cross-validation.
LABELS = ["grade_hi", "T_hi", "stage_hi", "dead3y", "VHL", "PBRM1"]


def balacc(pred, y) -> float:
    """Balanced accuracy: the mean of sensitivity and specificity."""
    y = np.asarray(y).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
    tnr = 1 - pred[y == 0].mean() if (y == 0).any() else 0.0
    return float((tpr + tnr) / 2)


def patients(cohort_csv: str, labels_csv: str) -> pd.DataFrame:
    """One row per patient: manufacturer family plus every clinical target.

    `cohort_csv` is the series-level table written by the download/QC pass;
    `labels_csv` is the output of `labels.py`. A patient's manufacturer is the
    modal manufacturer over their series.
    """
    coh = pd.read_csv(cohort_csv, low_memory=False)
    modal = coh.groupby("patient_id").vendor.agg(lambda s: s.value_counts().index[0])
    p = coh.drop_duplicates("patient_id")[["patient_id", "grade_hi"]].copy()
    p["vendor"] = p.patient_id.map(modal)
    L = pd.read_csv(labels_csv)
    return p.merge(L[["patient_id"] + LABELS[1:]], on="patient_id", how="left")


def draw(pat: pd.DataFrame, label: str, rng) -> dict:
    """One confounded study.

    The external split is filled first, with equal numbers in all four
    (manufacturer, label) cells, so manufacturer carries no information there.
    What remains is allocated so that GE scans are mostly label-positive and
    non-GE mostly label-negative, at roughly `CONF`.
    """
    cell = {k: list(rng.permutation(g.patient_id.values))
            for k, g in pat.groupby(["vendor", label])}
    for k in [("GE", 1.0), ("GE", 0.0), ("NONGE", 1.0), ("NONGE", 0.0)]:
        cell.setdefault(k, [])

    ext = sum((cell[k][:EXT] for k in cell), [])
    rest = {k: cell[k][EXT:] for k in cell}

    maj = [("GE", 1.0), ("NONGE", 0.0)]      # the confounded majority
    mnr = [("GE", 0.0), ("NONGE", 1.0)]      # the minority that dilutes it
    n_maj = sum(len(rest[k]) for k in maj)
    n_mnr_target = int(round(n_maj * (1 - CONF) / CONF))
    avail = sum(len(rest[k]) for k in mnr)

    conf = sum((rest[k] for k in maj), [])
    for k in mnr:
        conf += rest[k][:int(round(n_mnr_target * len(rest[k]) / max(avail, 1)))]

    conf = list(rng.permutation(conf))
    n_int = max(len(conf) // 4, 8)
    return dict(external=ext, internal=conf[:n_int], train=conf[n_int:])


def conf_rate(pat: pd.DataFrame, label: str, ids) -> float:
    """How often manufacturer and label coincide among `ids`."""
    q = pat[pat.patient_id.isin(ids)]
    return float(((q.vendor == "GE") == (q[label] == 1)).mean())


def cv_screen(X, y, fit_predict, reps: int = 5, folds: int = 5):
    """Ordinary patient-level cross-validation, with no confound.

    Used to decide which targets the network can learn at all, before asking
    what happens when the confound is introduced.
    """
    accs = []
    for rep in range(reps):
        idx = np.random.default_rng(rep).permutation(len(y))
        parts = np.array_split(idx, folds)
        pred = np.zeros(len(y), int)
        for te in parts:
            tr = np.setdiff1d(idx, te)
            pred[te] = fit_predict(X[tr], y[tr], X[te])
        accs.append(balacc(pred, y))
    return float(np.mean(accs)), float(np.std(accs))


def confounded(pat: pd.DataFrame, label: str, X_by_arm: dict, fit_predict, arms):
    """The confounded design, repeated over `SEEDS` draws.

    `X_by_arm[arm]` is a patient-level feature matrix whose rows line up with
    `pat`. Returns one row per (draw, arm).
    """
    res = []
    for seed in range(SEEDS):
        parts = draw(pat, label, np.random.default_rng(seed))
        ix = {k: np.where(pat.patient_id.isin(v))[0] for k, v in parts.items()}
        y = pat[label].values.astype(int)
        ge = (pat.vendor == "GE").values.astype(int)

        for arm in arms:
            X = X_by_arm[arm]
            r = dict(label=label, arm=arm, seed=seed,
                     n_train=len(ix["train"]), n_int=len(ix["internal"]),
                     n_ext=len(ix["external"]),
                     conf_train=conf_rate(pat, label, parts["train"]),
                     conf_external=conf_rate(pat, label, parts["external"]))
            preds = {k: fit_predict(X[ix["train"]], y[ix["train"]], X[ix[k]])
                     for k in ("train", "internal", "external")}
            for k, p in preds.items():
                r[k] = balacc(p, y[ix[k]])
            # On the external split manufacturer and target are independent, so
            # this is how much of the prediction is the manufacturer.
            r["scanner_agreement"] = float(
                (preds["external"] == ge[ix["external"]]).mean())
            res.append(r)
    return pd.DataFrame(res)


def report(R: pd.DataFrame, arms_pair=("raw", "processed")):
    """Print the per-arm summary and the paired Wilcoxon tests across draws."""
    from scipy.stats import wilcoxon

    cols = ["train", "internal", "external", "scanner_agreement",
            "conf_train", "conf_external"]
    g = R.groupby("arm")[cols].agg(["mean", "std"]).round(3)
    print(f"   train {R.n_train.iloc[0]} / internal {R.n_int.iloc[0]} / "
          f"external {R.n_ext.iloc[0]} patients")
    print(g.to_string(), flush=True)

    a = R[R.arm == arms_pair[0]].set_index("seed")
    b = R[R.arm == arms_pair[1]].set_index("seed")
    for k in ("internal", "external", "scanner_agreement"):
        dd = (b[k] - a[k]).dropna()
        if dd.abs().sum() > 0:
            print(f"   {arms_pair[1]}-{arms_pair[0]} {k:18s} {dd.mean():+.3f}  "
                  f"lower in {(dd < 0).sum()}/{len(dd)}  "
                  f"wilcoxon p={wilcoxon(dd).pvalue:.4f}", flush=True)
