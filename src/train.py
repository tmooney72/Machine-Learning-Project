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

repoRoot = Path(__file__).resolve().parent.parent
if str(repoRoot) not in sys.path:
    sys.path.insert(0, str(repoRoot))

from src.data import defaultDataDir, loadSplit, logMse
from src.models import StackedAirbnbEnsemble

warnings.filterwarnings("ignore")

SEED = 471

def buildSubmissionEnsemble():
    return StackedAirbnbEnsemble(
        nOofFolds=10,
        nBagFolds=5,
        svdComponents=48,
        randomState=SEED,
        blendL2Reg=0.005,
        cbD6Params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        },
        cbD8Params={
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        },
        cbHuberParams={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 12.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        },
        hgb63Params={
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
        hgb31Params={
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
        etParams={
            "n_estimators": 200,
            "max_depth": 18,
            "max_features": 0.45,
            "min_samples_leaf": 5,
            "n_jobs": -1,
        },
        mlpParams={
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
        dest="dataDir",
        metavar="DATA_DIR",
        type=Path,
        default=defaultDataDir,
        help="Directory containing train/dev .X, .txt, .RT files.",
    )
    parser.add_argument(
        "--fit-on",
        dest="fitOn",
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

    outPath = args.out or (
        Path("models/submission_model.joblib")
        if args.fitOn == "train+dev"
        else Path("models/train_only_model.joblib")
    )
    outPath.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    xTr, txtTr, yTr = loadSplit(args.dataDir, "train")
    xDev, txtDev, yDev = loadSplit(args.dataDir, "dev")

    if args.fitOn == "train":
        xFit, txtFit, yFit = xTr, txtTr, yTr
        print(f"Training submission pipeline on TRAIN only ({len(xFit)} rows)...")
    else:
        xFit = pd.concat([xTr, xDev], axis=0, ignore_index=True)
        txtFit = txtTr + txtDev
        yFit = np.concatenate([yTr, yDev])
        print(f"Training submission pipeline on TRAIN+DEV ({len(xFit)} rows)...")

    model = buildSubmissionEnsemble()
    model.fit(xFit, txtFit, yFit, verbose=True)

    if args.fitOn == "train":
        devPreds = model.predict(xDev, txtDev)
        devScore = logMse(yDev, devPreds)
        print(f"\nTrain-only model Dev Log MSE: {devScore:.5f}")

    # drop the stored cross-check predictions from training so the model file is smaller
    model.oofPreds_ = {}

    joblib.dump(model, outPath, compress=("lzma", 1))
    sizeMb = outPath.stat().st_size / (1024 * 1024)
    print(f"Saved model to {outPath} ({sizeMb:.2f} MB) in {time.time() - t0:.1f}s.")
    if sizeMb >= 100.0:
        raise RuntimeError(f"Saved model {outPath} exceeds 100 MB limit ({sizeMb:.2f} MB)!")

    # save basic run info next to the model
    metaPath = outPath.with_suffix(".meta.json")
    meta = {
        "fit_on": args.fitOn,
        "n_rows": int(len(xFit)),
        "random_state": SEED,
        "model_size_mb": round(sizeMb, 3),
        "blend_weights": model.weights_,
    }
    if args.fitOn == "train":
        meta["dev_log_mse"] = float(devScore)
    with open(metaPath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
