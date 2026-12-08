# Physics-guided deep learning for magnetic inversion using parametric source constraints

Code and data for:

> Nimatullah, Sarkar, K., Maurya, S., Singh, A. *Physics-Guided Deep Learning for Magnetic Inversion Using Parametric Source Constraints.* Submitted to Computers & Geosciences.

The method inverts a ground magnetic profile in three steps:

1. **BodyNet**, a 1-D residual CNN, predicts eight candidate parametric source models from the anomaly.
2. **Physics-based refinement** fits the candidate models to the data with the magnetic forward operator and selects the number of sources.
3. The **parametric-guided U-Net** uses the anomaly and the refined parametric model to predict the susceptibility section and the source occupancy probability.

The results are compared with smooth and sparse SimPEG inversions, the parametric model and a U-Net without the parametric input.

## Repository contents

| File | Content |
|---|---|
| `profile1_nb1_training.ipynb` | Profile 1: training of BodyNet, the baseline U-Net and the parametric-guided U-Net |
| `profile1_nb2_synthetic_tests.ipynb` | Profile 1: synthetic tests with regular and irregular sources, comparison of all methods, calibration of the uncertainty |
| `profile1_nb3_field_inversion.ipynb` | Profile 1: field-data inversion, ensemble uncertainty and export of the figure data |
| `profile1_nb4_ablation.ipynb` | Profile 1: ablation study |
| `profile2_nb1_training.ipynb` | Profile 2: training |
| `profile2_nb2_synthetic_tests.ipynb` | Profile 2: synthetic tests |
| `profile2_nb3_field_inversion.ipynb` | Profile 2: field-data inversion |
| `data/pro1.csv`, `data/pro5.csv` | Ground magnetic data of Profile 1 and Profile 2 (see `data/README.md`) |
| `data/surface_susceptibility.csv` | Surface susceptibility measurements at sites S1–S3 |
| `figures/export_for_figures.py` | Last cell of notebook 3: writes `<PROFILE>_paper_figures.mat` |
| `figures/paper_figures.m` | MATLAB script for the figures of the paper |

Profile 1 and Profile 2 are named `PR1` and `PR5` in the code and file names.

## Requirements

Python 3.10 or newer and a CUDA GPU (the results were computed on Kaggle with an NVIDIA T4).

```
pip install -r requirements.txt
```

The figures need MATLAB R2021a or newer.

## How to run

Run the notebooks of each profile in order (1, 2, 3, then 4 for the ablation). Each notebook writes its trained networks and results to `dl_outputs/` (on Kaggle: `/kaggle/working`), and the next notebook reads them from there.

- **On Kaggle:** add the `data` folder and the outputs of the previous notebooks as inputs.
- **Locally:** keep the notebooks in the repository root next to the `data` folder, and start Jupyter from the repository root.

The profile is set in the configuration cell (`PROFILE = "PR1"` or `"PR5"`). The settings used in the paper are already set in each notebook.

To make the figures, run notebook 3 of both profiles to obtain `PR1_paper_figures.mat` and `PR5_paper_figures.mat`. Then run `figures/paper_figures.m` in the folder containing these files.

## License

MIT License (see `LICENSE`).

## Contact

Nimatullah, Department of Earth Sciences, Indian Institute of Technology Bombay (nimatullahkhan24@gmail.com).
