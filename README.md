# Watershed Strategies for Tumor Cellularity Estimation in Pancreatic Cancer

> **All rights reserved.** This work may not be copied, used, modified, or redistributed without prior written authorization from the copyright holders. See [LICENSE](LICENSE).

Tumor cellularity is the percentage of nuclei in a tissue sample that are tumor nuclei. This project estimates it by counting nuclei in H&E-stained pancreatic cancer images, and compares how different watershed seed-placement strategies affect the result.

**Status:** work in progress. Results may change.

## Method

1. **Segmentation.** An attention U-Net with an ImageNet-pretrained ResNet-34 encoder predicts four maps: tumor nuclei, all nuclei, distance, and density.
2. **Splitting.** Watershed separates touching nuclei, using one of three seed-spacing strategies:
   - Fixed-spacing (global): one radius for the whole image
   - Fixed-spacing (tiled): a fixed radius, applied tile by tile
   - Density-conditioned: a radius for each tile, set from the predicted density
3. **Cellularity.** `TC = 100 × tumor nuclei / all nuclei`

## Dataset

The training set of the [PAIP 2023 challenge](https://2023paip.grand-challenge.org/): 53 pancreatic cancer cases, each 1024 × 1024 pixels. The data is not included in this repository and must be obtained from the challenge organizers under their terms.

## Repository layout

| Path | Contents |
|---|---|
| [`src/tumor_cellularity/`](src/tumor_cellularity) | The pipeline as a Python package |
| [`src/pipeline.py`](src/pipeline.py) | The original single-file script from the notebook |
| [`notebooks/`](notebooks) | The Kaggle notebook with its saved outputs (about 14 MB, so GitHub may not preview it) |
| [`configs/`](configs) | Settings for a local run and for Kaggle |
| [`results/`](results) | Tables, training log and figures from the saved run |
| [`tests/`](tests) | Tests on synthetic data |

In the code, the density-conditioned strategy is called DCW.

## Running it

```bash
pip install -e .
```

Place the data as below, or edit the paths in `configs/default.yaml`:

```
data/
  Tumor_cellularity_mpp.xlsx     columns: ID, TC, MPP
  images/<ID>.png
  masks/tumor/<ID>_tumor.tif
  masks/nontumor/<ID>_nontumor.tif
```

```bash
# short check of every stage (2 folds, 3 epochs)
python -m tumor_cellularity --config configs/default.yaml --quick

# full run; the saved run took about 2.5 hours on a Kaggle T4 GPU
python -m tumor_cellularity --config configs/default.yaml
```

Tables, figures and checkpoints are written to `outputs/`. On Kaggle, use `configs/kaggle.yaml`. To run the tests: `pip install -e ".[dev]"`, then `pytest`.

The original script did not seed the augmentation, so its results vary between runs. The package seeds it.

## Results

Case-level 5-fold cross-validation on 53 cases, from the run saved in the notebook. MAE and bias are in percentage points, measured against the pathologist's value. Full tables and logs are in [`results/`](results).

| Method | MAE [95% CI] | Pearson r | Bias |
|---|---|---|---|
| Area ratio (U-Net, calibrated) | 11.55 [9.48, 13.76] | 0.67 | +0.05 |
| Fixed-spacing watershed (global, r = 10) | **10.38** [8.04, 12.73] | 0.77 | −4.80 |
| Density-conditioned watershed | 10.49 [8.43, 12.69] | 0.74 | +0.40 |
| Counting inside ground-truth masks (uses annotation) | 2.75 [2.21, 3.32] | 0.98 | −0.69 |

- Global fixed spacing had a slightly lower error than density-conditioned spacing, but the difference is not significant (paired bootstrap).
- Counting inside the ground-truth masks gave a much lower error, which suggests that segmentation is the main source of error.
- Mean best validation Dice was 0.47 for tumor nuclei and 0.52 for all nuclei.

![Pipeline on the median-cellularity case](results/figures/fig_pipeline_median_tc.png)

![Error by method](results/figures/fig_mae_by_method.png)

## Permission

To request authorization, contact the repository owner.
