# ctkit

CT image processing for AI and radiomics. `ctkit` makes CT processing simple
and reproducible: a protocol is a {class}`~ctkit.ProcessingConfig` you can
print, save to YAML and publish alongside a paper, and applying it to one scan
or a whole cohort is one call.

![The ctkit pipeline](_static/pipeline.png)

```python
import ctkit

ctkit.download("tcga-kirc", "data/tcga_kirc_raw", limit=20)

data = ctkit.Dataset("data/tcga_kirc_raw")
data.filter(min_slices=25).process("tcga-kirc", out_dir="data/processed")
```


```{toctree}
:maxdepth: 2
:caption: User guide

installation
quickstart
pipeline
reproducibility
cli
```

```{toctree}
:maxdepth: 1
:caption: Notebooks

notebooks/quickstart
notebooks/scanner_confounding
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

## Relationship to tcia-radiology-processing

This package grew out of the protocol in
[pachterlab/tcia-radiology-processing](https://github.com/pachterlab/tcia-radiology-processing),
which documents the same pipeline as a step-by-step notebook. That repository
remains the written protocol; `ctkit` is the library implementation of it.

## License

BSD 2-Clause. Issues and pull requests are welcome on
[GitHub](https://github.com/pachterlab/ctkit).
