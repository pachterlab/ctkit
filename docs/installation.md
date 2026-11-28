# Installation

`ctkit` needs Python 3.10 or newer.

```sh
pip install ctkit
```

The base install covers downloading, quality control, every preprocessing step
and saving. Heavier dependencies are optional extras:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `segmentation` | TotalSegmentator (and PyTorch) | `segment`, and protocols that segment organs |
| `radiomics` | pyradiomics | `radiomics` feature extraction |
| `notebook` | IPython, ipykernel, ipywidgets | Interactive viewing in Jupyter |
| `dicom` | dcm2niix | DICOM conversion with dcm2niix (SimpleITK is used otherwise) |
| `all` | All of the above | Everything |

```sh
pip install 'ctkit[all]'
```

## From source

```sh
git clone https://github.com/pachterlab/ctkit
cd ctkit
pip install -e '.[all,test]'
pytest
```

## Building these docs

```sh
pip install -e '.[docs]'
make -C docs html   # open docs/_build/html/index.html
```
