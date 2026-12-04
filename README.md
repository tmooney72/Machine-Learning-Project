# DATA 471 Final Project — Task 12: Inside Airbnb Seattle

Nightly USD price regression for Seattle Airbnb listings (evaluated by log MSE). All models and preprocessing steps are trained from scratch on the provided course data with fixed seed `471`.

## Setup

Requires Python 3.12+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the Task 12 data files in `data/task12_airbnb_seattle/` (ignored by git):

```text
data/task12_airbnb_seattle/
  feature_names.txt
  train.X, train.txt, train.RT
  dev.X,   dev.txt,   dev.RT
  test.X,  test.txt
```

## Predict Command

Loads the saved model `models/submission_model.joblib` (trained on `train+dev`, no retraining) and writes test predictions to `task12.RT`:

```bash
python src/predict.py \
  --x data/task12_airbnb_seattle/test.X \
  --txt data/task12_airbnb_seattle/test.txt \
  --out task12.RT
```

## Retrain Command

Retrains the submission model on `train+dev` and overwrites `models/submission_model.joblib`:

```bash
python src/train.py --fit-on train+dev --out models/submission_model.joblib
```

To train on `train` only and evaluate on `dev` (dev log MSE: `0.1203`):

```bash
python src/train.py --fit-on train --out models/train_only_model.joblib
```

## Experiments and Figures

```bash
python src/experiments.py
python src/make_figures.py
```

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   ├── train.py
│   ├── predict.py
│   ├── experiments.py
│   └── make_figures.py
├── models/
│   ├── submission_model.joblib
│   └── submission_model.meta.json
├── results/
│   ├── model_comparison.csv
│   ├── ensemble_components.csv
│   ├── sweep_ridge_alpha.csv
│   ├── sweep_catboost.csv
│   ├── sweep_hgb.csv
│   ├── learning_curve.csv
│   ├── feature_importances.csv
│   ├── error_analysis.csv
│   └── best_config.json
└── figures/
    ├── tuning_and_learning_curves.png
    └── dev_residuals.png
```
