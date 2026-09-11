"""Run the TCGA-KIRC confounded-cohort experiment and write the table for Figure 4.

Two passes over the tumour crops cached by `cache_tumor.py`:

1. An ordinary patient-level cross-validation screen with no confound, used to
   decide which targets the network can learn at all. Only targets it can learn
   are worth asking the confound question about.
2. The confounded design, repeated over 15 random draws, for the three targets
   that screened highest. Each draw is scored raw and processed, so the two arms
   are paired and can be compared with a signed-rank test.

The only difference between the arms is the preprocessing behind the cached
crops. Normalization is applied here rather than in the cache, because the
`processed` arm z-scores each volume and that belongs with the model.

Usage
-----
    python run_cnn.py --grid tumor_grid.npz \\
                      --cohort tables/series_cohort.csv --labels tables/patient_labels.csv \\
                      --out ../results/fig4_kirc_cnn.csv

Needs PyTorch. On 16 CPU threads the full run is a few hours; there is nothing
to gain from a GPU at this size.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

import cohort as C
import model as M

#: The three targets the screen found learnable. Figure 4 has one column each.
CONFOUNDED_TARGETS = ["T_hi", "stage_hi", "grade_hi"]


def normalize(a):
    """Per-volume z-scoring: the ctkit normalize step, at training time."""
    flat = a.reshape(len(a), -1)
    m = flat.mean(1)[:, None, None, None]
    s = flat.std(1)[:, None, None, None] + 1e-6
    return ((a - m) / s).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--grid", required=True, help="the .npz from cache_tumor.py")
    parser.add_argument("--cohort", required=True, help="series-level cohort table")
    parser.add_argument("--labels", required=True, help="the .csv from labels.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--targets", nargs="*", default=CONFOUNDED_TARGETS)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--skip-screen", action="store_true",
                        help="go straight to the confounded design")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    z = np.load(args.grid, allow_pickle=True)
    pat = (C.patients(args.cohort, args.labels)
           .set_index("patient_id").reindex(z["patient"]).reset_index())
    print("patients", len(pat), flush=True)

    # The raw arm is left on its archived intensity scale; the processed arm is
    # z-scored, which is the last step of the protocol.
    X_by_arm = {"raw": z["raw"].astype(np.float32),
                "processed": normalize(z["processed"])}

    if not args.skip_screen:
        print("\n### patient-level 5-fold CV, no confound (2 reps)")
        for label in C.LABELS:
            ok = (pat[label].notna() & pat.vendor.notna()).values
            for arm, X in X_by_arm.items():
                mean, sd = C.cv_screen(X[ok], pat.loc[ok, label].values.astype(int),
                                       M.fit_predict, reps=2)
                print(f"  {label:9s} {arm:10s} n={ok.sum():3d} "
                      f"bal.acc {mean:.3f} +/- {sd:.3f}", flush=True)

    out = []
    for label in args.targets:
        ok = (pat[label].notna() & pat.vendor.notna()).values
        q = pat[ok].reset_index(drop=True)
        Xa = {arm: X[ok] for arm, X in X_by_arm.items()}
        print(f"\n== confounded design, {label} ({len(q)} patients)")
        R = C.confounded(q, label, Xa, M.fit_predict, ["raw", "processed"])
        C.report(R)
        out.append(R)

    pd.concat(out).to_csv(args.out, index=False)
    print("\nwrote", args.out, flush=True)


if __name__ == "__main__":
    main()
