"""Train the Task 12 model and save it to models/."""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import DEFAULT_DATA_DIR, load_split, log_mse
from src.models import StackedAirbnbEnsemble

warnings.filterwarnings("ignore")

SEED = 471

def build_submission_ensemble():
    return StackedAirbnbEnsemble(
        n_oof_folds=10,
        n_bag_folds=5,
        svd_components=48,
        random_state=SEED,
        blend_l2_reg=0.005,
        cb_d6_params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        },
        cb_d8_params={
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        },
        cb_huber_params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        },
        hgb63_params={
            "max_iter": 1000,
            "learning_rate": 0.03,
            "max_leaf_nodes": 63,
            "min_samples_leaf": 25,
            "l2_regularization": 1.0,
            "max_features": 0.6,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 40,
        },
        hgb31_params={
            "max_iter": 1000,
            "learning_rate": 0.025,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 2.0,
            "max_features": 0.45,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 40,
        },
        et_params={
            "n_estimators": 200,
            "max_depth": 18,
            "max_features": 0.45,
            "min_samples_leaf": 5,
            "n_jobs": -1,
        },
        mlp_params={
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "alpha": 2.0,
            "learning_rate_init": 1e-3,
            "max_iter": 400,
            "early_stopping": True,
            "validation_fraction": 0.12,
            "n_iter_no_change": 25,
            "batch_size": 128,
        },
    )

def main():
    parser = argparse.ArgumentParser(description="Train Task 12 Airbnb price regression model.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing train/dev .X, .txt, .RT files.",
    )
    parser.add_argument(
        "--fit-on",
        choices=["train", "train+dev"],
        default="train+dev",
        help="Fit on 'train' only (for dev verification) or 'train+dev' (submission model).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for saved joblib model.",
    )
    args = parser.parse_args()

    out_path = args.out or (
        Path("models/submission_model.joblib")
        if args.fit_on == "train+dev"
        else Path("models/train_only_model.joblib")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    X_tr, txt_tr, y_tr = load_split(args.data_dir, "train")
    X_dev, txt_dev, y_dev = load_split(args.data_dir, "dev")

    if args.fit_on == "train":
        X_fit, txt_fit, y_fit = X_tr, txt_tr, y_tr
        print(f"Training submission pipeline on TRAIN only ({len(X_fit)} rows)...")
    else:
        X_fit = pd.concat([X_tr, X_dev], axis=0, ignore_index=True)
        txt_fit = txt_tr + txt_dev
        y_fit = np.concatenate([y_tr, y_dev])
        print(f"Training submission pipeline on TRAIN+DEV ({len(X_fit)} rows)...")

    model = build_submission_ensemble()
    model.fit(X_fit, txt_fit, y_fit, verbose=True)

    if args.fit_on == "train":
        dev_preds = model.predict(X_dev, txt_dev)
        dev_score = log_mse(y_dev, dev_preds)
        print(f"\nTrain-only model Dev Log MSE: {dev_score:.5f}")

    # clear OOF predictions so the saved file stays smaller
    model.oof_preds_ = {}

    joblib.dump(model, out_path, compress=("lzma", 1))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved model to {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s.")
    if size_mb >= 100.0:
        raise RuntimeError(f"Saved model {out_path} exceeds 100 MB limit ({size_mb:.2f} MB)!")

    # save basic run info next to the model
    meta_path = out_path.with_suffix(".meta.json")
    meta = {
        "fit_on": args.fit_on,
        "n_rows": int(len(X_fit)),
        "random_state": SEED,
        "model_size_mb": round(size_mb, 3),
        "blend_weights": model.weights_,
    }
    if args.fit_on == "train":
        meta["dev_log_mse"] = float(dev_score)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
