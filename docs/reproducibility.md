# Reproducibility

Every run that writes a cohort to disk writes `processing_config.yaml` next to
it. To reproduce a dataset, or to hand one to a collaborator:

```python
ctkit.Dataset("data/raw").process(
    "data/processed/processing_config.yaml", out_dir="rerun"
)
```

{func}`~ctkit.process` takes a protocol as a {class}`~ctkit.ProcessingConfig`,
a path to a saved one, or the name of a collection whose curated protocol to
use.

## Writing a protocol

```python
config = ctkit.ProcessingConfig.for_dataset("tcga-kirc")
config = config.replace(clip_min=-150)        # a new protocol; the original is unchanged
config.to_yaml("my_protocol.yaml")

ctkit.Dataset("data/raw").process("my_protocol.yaml", out_dir="data/processed")
```

A protocol is plain data: print it, edit its fields, save it to YAML, and cite
it in a methods section. {meth}`~ctkit.ProcessingConfig.minimal` and
{meth}`~ctkit.ProcessingConfig.radiomics` are starting points for protocols of
your own.
