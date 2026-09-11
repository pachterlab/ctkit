# Figures for the manuscript

Scripts that regenerate every figure panel in the `ctkit` paper. Nothing here is
imported by the package, and the package does not import anything here: these are
standalone scripts that call the public API, kept next to it so that a figure and
the code behind it travel together.

Run them from this directory.

```sh
pip install 'ctkit[all]'
pip install -r requirements.txt        # psutil, torch: only the extras these scripts add
```

## The figures

| figure | what makes it | output |
| --- | --- | --- |
| 1 | `fig1_pipeline.py` | `panels/fig1/*.png`, `results/fig1_pipeline_cost.csv` |
| 2 | `fig2_orientations.py` | `panels/fig2/*.png`, `panels/fig2/Fig2.png` |
| 3 | `fig3_simulation.py` then `fig3_plot.py` | `results/fig3_ablation.csv`, `panels/Fig3.png` |
| 4 | `fig4_kirc/run_cnn.py` then `fig4_plot.py` | `results/fig4_kirc_cnn.csv`, `panels/Fig4.png` |

```sh
python fig1_pipeline.py                 # ~3 min without segmentation, ~30 min with
python fig2_orientations.py             # ~1 min
python fig3_simulation.py && python fig3_plot.py     # ~2 min, no GPU, no download
python fig4_plot.py                     # seconds, from the committed table
```

Figures 3 and 4 are drawn entirely by these scripts. Figures 1 and 2 are
assembled from the panels the scripts write: the boxes, arrows and labels of the
pipeline schematic, and the `a.`/`b.` grouping of the orientation figure, were
laid out by hand. `fig2_orientations.py` also writes a `Fig2.png` composite that
reproduces the published arrangement directly.

Three elements of Figure 1 are drawn artwork rather than pictures of data — the
funnel for the filtering step, the `.dcm`→`.nii` icons for conversion, and the
network at the end. Every other thumbnail in that figure is a panel written by
`fig1_pipeline.py`.

## What each script needs

**`fig1_pipeline.py`** downloads one pinned public TCIA series (TCGA-KICH, patient
TCGA-KM-8438) and runs the protocol on it a step at a time, saving the volume
after each step and recording what the step cost. Pass `--series` for any other
SeriesInstanceUID. The segmentation step needs TotalSegmentator; without it, pass
`--skip-segmentation` and the steps that depend on a mask are left out. The
memory column needs `psutil`; without it the time and storage columns are still
measured.

The cost table depends on the machine and on the series, so the numbers will not
match the published ones exactly. What the figure is reporting is the shape of
the cost: segmentation dominates the wall clock and the memory, and everything
else is seconds.

**`fig2_orientations.py`** uses the same series and calls `orient()` once for each
of the eight axial anatomical orders. The slice index is the same in every panel,
which is the point — once the slice axis flips, the same index is a different
level of the body, and the two halves of the figure sit at different levels
because of it.

**`fig3_simulation.py`** needs no download and no GPU. It builds the synthetic
two-scanner cohort, runs the linear probe under each preprocessing
configuration, and writes the table. `fig3_plot.py` draws from that table, so the
figure cannot drift from the numbers behind it. The same simulation is walked
through with the reasoning written out in
[`../notebooks/scanner_confounding.ipynb`](../notebooks/scanner_confounding.ipynb);
this script is the headless version.

**`fig4_kirc/`** is the TCGA-KIRC experiment. It needs expert tumour masks that
are not redistributable, so the result table it produces is committed at
`results/fig4_kirc_cnn.csv` and `fig4_plot.py` draws the published figure from
that file alone. See [`fig4_kirc/README.md`](fig4_kirc/README.md) for what is
needed to re-run the experiment itself.

## Committed results

`results/` holds the derived tables the figures are drawn from, so that a figure
can be redrawn without re-running the experiment behind it:

- `fig3_ablation.csv` — regenerated in about two minutes by `fig3_simulation.py`
- `fig4_kirc_cnn.csv` — the run behind Figure 4, which cannot be regenerated from
  public data alone

`fig1_pipeline_cost.csv` is not committed: it is a measurement of the machine it
was run on as much as of the pipeline, and a copy from somewhere else would only
be misleading. Run `fig1_pipeline.py` to get your own.

`data/` and `panels/` are scratch and output directories, and are not committed.
