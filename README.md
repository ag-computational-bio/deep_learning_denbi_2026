# de.NBI Deep Learning Workshop 2026

<p align="center">
  <img align="left" height="45" src="assets/Logo_CBIO1.png" alt="cb">
  <img align="right" height="45" src="assets/DeNBI_Logo_rgb.png" alt="de.NBI">
  <a href="https://www.python.org/downloads/release/python-3130/">
    <img src="https://img.shields.io/badge/Python-3.13-green.svg" alt="Python: 3.13">
  </a>
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-darkred" alt="Code License: MIT">
  </a>
  </a>
  <a href="https://creativecommons.org">
    <img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-blue" alt="Slides License: CC BY 4.0">
  </a>
</p>
<br clear="both">

Instructional materials for the de.NBI [Introduction to Deep Learning 2026](https://www.denbi.de/training-courses-2026/2153-introduction-to-deep-learning-2026) workshop.

The code trains and evaluates neural networks using antimicrobial peptide data. It includes a binary classifier that distinguishes antimicrobial peptides (AMPs) from non-antimicrobial peptides and a regression model that predicts minimum inhibitory concentration (MIC) values.
 
## Contents
 
```
.
├── LICENSE
├── README.md
├── pyproject.toml
├── data/                     # input tables, see "Data" below
├── slides/                   # lecture slides as PDF
└── src
    ├── __init__.py
    ├── classification.py     # binary task
    ├── evaluate.py           # metrics and plots
    ├── main.py               # entry point and configuration
    ├── models_classification.py
    ├── models_regression.py
    ├── preprocessing.py      # loading, labelling, splitting, scaling, encoding
    └── regression.py         # MIC regression
```
 
## Installation
 
Requires Python 3.13.
 
```bash
git clone https://github.com/ag-computational-bio/deep_learning_denbi_2026.git
cd deep_learning_denbi_2026
 
python -m venv .venv
source .venv/bin/activate 
pip install -e .
```
 
`pip install -e .` reads `pyproject.toml` and installs all dependencies.
 
## Data

| File | Content                                                          |
| --- |------------------------------------------------------------------|
| `grampa_dedup_active_amps.tsv.gz` | antimicrobial peptides with MIC measurements                     |
| `uniprot.bacteria.nonAMP.tsv.gz` | bacterial proteins from UniProt without antimicrobial annotation |
 
Both carry a `sequence` column and 39 physicochemical descriptors.
 
## Running the models
 
Run everything from the repository root — the paths in `Config` are relative to
the working directory:
 
```bash
python src/main.py
```
 
This runs the classification task first, then the regression task, and writes
all figures to a `plots/` directory.
 
To change settings, edit the `Config` dataclass in `src/main.py`:
 
```python
from main import Config, main
 
main(Config(epochs=20, batch_size=128), verbose=1)
```
 
## Configuration
 
| Field | Default | Meaning |
| --- | --- | --- |
| `seq_len` | `50` | sequence length after padding |
| `active_max` / `inactive_min` | `35.0` / `100.0` | MIC thresholds for active and inactive peptides |
| `regression_bacterium` | `"E. coli"` | organism the regression is restricted to |
| `val_size` / `test_size` | `0.2` / `0.1` | split proportions |
| `seed` | `42` | random seed for splits and weight initialisation |
| `epochs` / `batch_size` | `100` / `64` | training settings |
| `patience` | `3` | epochs without improvement before early stopping |
| `learning_rate` | `1e-4` | Adam learning rate |
| `descriptors` | 16 columns | descriptor features used by the dense models |
 
## Slides
 
`slides/` holds the lecture slides as PDF.
 
## Contact
[Contact: deeplearning@computational.bio](mailto:deeplearning@computational.bio)
 
* [Sonja Diedrich](mailto:sonja.diedrich@computational.bio.uni-giessen.de)
* [Dominik March](mailto:dominik.march@uni-giessen.de)
* [Julian M. Hahnfeld](mailto:julian.hahnfeld@computational.bio.uni-giessen.de)
* [Lukas Beierle](mailto:lukas.beierle@computational.bio.uni-giessen.de)

For problems with the code, please open an issue in this repository.
 
## License
 
* **Code:** Licensed under the [MIT License](LICENSE).
* **Slides & Presentation Materials:** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](slides/LICENSE).
