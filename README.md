# WNPSH predictability with a probabilistic deep-learning model

A probabilistic deep learning framework for 1-month prediction of the Western North Pacific Subtropical High (WNPSH).

Code for the paper:
> Maeda, Y., Satoh, M. Distinct precursor pathways shape asymmetric predictability of the western North Pacific subtropical high. Communications Earth & Environment (under review).

Trained model weights and derived data are archived separately: https://doi.org/10.5281/zenodo.24641778 (data). The results in the paper were produced with v1.0.0 of this repository, archived at Zenodo: https://doi.org/10.5281/zenodo.24738623

## Repository structure
```
wnpsh-predictability/
├── data/
│   └── wnpsh_eddy_idx_5d_rm.npz      # WNPSH eddy index (PC1, 5-day running mean)
├── results/                          # outputs; large files are on Zenodo (see below)
│   ├── array/fine-tuning/            # forecasts (mu, log sigma) for all leads, folds and seeds
│   ├── model/fine-tuning/09/         # trained weights, 9-day lead, fold 3, 10 seeds
│   ├── integrated_gradients/         # Integrated Gradients results
│   ├── perturbation/09/              # perturbation experiments, 9-day lead
│   └── events.csv                    # peak events: date, PC1 value, sign, Good/Poor
├── src/
│   ├── model.py                      # Conv3D + self-attention probabilistic model
│   ├── pretraining.py                # pretraining on d4PDF
│   ├── finetuning.py                 # fine-tuning on ERA5 (three-fold cross-validation)
│   ├── callbacks/EarlyStopping.py    # early stopping on the validation loss
│   ├── ig.py                         # Integrated Gradients
│   ├── perturbation.py               # regional perturbation experiments
│   └── analysis/                     # notebooks that reproduce the figures
│       ├── 01_evaluate.ipynb
│       ├── 02_windows_of_opportunity.ipynb
│       ├── 03_integrated_gradients.ipynb
│       └── 04_perturbation.ipynb
├── requirements.txt
└── LICENSE
```


## Requirements

The code has been tested with the following main packages:

- python
- pandas
- scikit-learn
- torch
- captum
- numpy
- netCDF4
- scipy
- matplotlib
- cartopy


## Installation

We recommend using a conda environment:

```bash
conda create -n wnpsh-dl python=3.9.23
conda activate wnpsh-dl
pip install -r requirements.txt
```


## Data
Input data are not redistributed in this repository.

- ERA5: Copernicus Climate Data Store (https://cds.climate.copernicus.eu)
- d4PDF: Data Integration and Analysis System (DIAS; https://diasjp.net)

Trained weights, forecasts and analysis outputs are available at Zenodo (https://doi.org/10.5281/zenodo.24641778).

## Figures
| Notebook | Figures |
|---|---|
| `01_evaluate.ipynb` | Figs. 1, 2 |
| `02_windows_of_opportunity.ipynb` | Figs. 3, 4 |
| `03_integrated_gradients.ipynb` | Fig. 5 |
| `04_perturbation.ipynb` | Fig. 6 |

## Notes
- This code may require a large amount of memory depending on the experiment settings and data size.
- Running the full workflow on a laptop may be impractical.
- GPU usage is recommended for training the deep learning model, although inference and evaluation can be performed on CPU if necessary.
- In our tests, the training workflow ran on a single NVIDIA GH100 GPU. This is provided as a reference environment, not as a strict requirement.
- The authors are not responsible for any issues or damages arising from the use of this repository.


## Authors

- Yuki Maeda
- Masaki Satoh

Affiliation: Atmosphere and Ocean Research Institute, The University of Tokyo

## Contact

For questions regarding this repository, please contact:

- Yuki Maeda  
  [maeda-y@aori.u-tokyo.ac.jp](mailto:maeda-y@aori.u-tokyo.ac.jp)

## License

This repository is released under the MIT License.  
See the [LICENSE](./LICENSE) file for details.

