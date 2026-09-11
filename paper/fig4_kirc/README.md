# The TCGA-KIRC confounded-cohort experiment (Figure 4)

A 3D convolutional network is trained on expert tumour crops from 154 TCGA-KIRC
patients, under a cohort in which scanner manufacturer predicts the clinical
target for 83% of training patients and is independent of it in the external
split. Each of 15 random draws is run twice, on the raw volumes and on the same
volumes after the `ctkit` protocol, so the two arms are paired.

## What is here

| file | what it does |
| --- | --- |
| `cache_tumor.py` | tumour crops from the segmented volumes, raw and processed, onto one grid |
| `labels.py` | clinical and mutation targets from the GDC tables |
| `cohort.py` | the confounded draws, the cross-validation screen, the scoring |
| `model.py` | the 3D CNN, its training schedule, and the two-init ensemble |
| `run_cnn.py` | the driver: screen, then the confounded design, then the table |
| `tables/series_cohort.csv` | the imaging cohort: one row per series, with manufacturer and grade |
| `tables/patient_labels.csv` | the output of `labels.py`, committed so it need not be rebuilt |

The result table this produces is committed at `../results/fig4_kirc_cnn.csv`, and
`../fig4_plot.py` draws the figure from it.

## Data you need, and the one piece that is not public

The imaging is public: TCGA-KIRC is on TCIA and `ctkit.download("tcga-kirc", ...)`
fetches it. The clinical targets are public: they come from the GDC clinical
table and the MC3 mutation calls, and `tables/patient_labels.csv` is already the
result of running `labels.py` over them.

**The tumour masks are not redistributable.** They are expert contours drawn on
the TCGA-KIRC series, not the TotalSegmentator organ masks that `ctkit` produces,
and they are what defines the crop each arm is measured on. Without them
`cache_tumor.py` cannot be run, and therefore neither can `run_cnn.py`.

This is why `../results/fig4_kirc_cnn.csv` is committed. It is the output of the
run behind the published figure, and it is what makes Figure 4 reproducible
without the masks. Everything downstream of it — the figure, the summary
statistics, the Wilcoxon tests — regenerates from that file alone.

With an equivalent set of tumour masks, the whole chain runs:

```sh
# 1. crops, raw and processed, for every patient (needs the masks)
python cache_tumor.py --root /path/to/segmented_volumes --out tumor_grid.npz

# 2. optional: rebuild the clinical targets rather than using the committed copy
python labels.py --cohort tables/series_cohort.csv \
                 --clinical clinical_tcga.tsv \
                 --maf mc3.v0.2.8.PUBLIC.oncokb.maf.gz \
                 --out tables/patient_labels.csv

# 3. the experiment
python run_cnn.py --grid tumor_grid.npz \
                  --cohort tables/series_cohort.csv \
                  --labels tables/patient_labels.csv \
                  --out ../results/fig4_kirc_cnn.csv

# 4. the figure
cd .. && python fig4_plot.py
```

Step 3 needs PyTorch and takes a few hours on 16 CPU threads. The network is
small enough that a GPU buys little.

## Notes on the design

The draws resample the same 154 patients, so the signed-rank tests across draws
measure how consistent the difference between arms is, not significance in an
independent population. The caption says so, and it is the main limitation of the
experiment.

Grade is included as the target the cross-validation screen showed the network
could *not* learn. It is the control: preprocessing still removes the
manufacturer signal there, without improving external accuracy, which is what
should happen when there is no imaging signal to recover.
