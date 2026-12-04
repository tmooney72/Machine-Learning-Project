"""Helper functions for loading data, computing log MSE, and saving predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

defaultDataDir = Path("data/task12_airbnb_seattle")

# default column names from feature_names.txt
defaultFeatureNames = [
    "latitude",
    "longitude",
    "minimum_nights",
    "maximum_nights",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "reviews_per_month",
    "host_listings_count",
    "host_total_listings_count",
    "calculated_host_listings_count",
    "host_response_rate",
    "host_acceptance_rate",
    "host_is_superhost",
    "host_has_profile_pic",
    "host_identity_verified",
    "instant_bookable",
    "host_days",
    "days_since_first_review",
    "days_since_last_review",
    "neighbourhood_group_cleansed=Ballard",
    "neighbourhood_group_cleansed=Beacon Hill",
    "neighbourhood_group_cleansed=Capitol Hill",
    "neighbourhood_group_cleansed=Cascade",
    "neighbourhood_group_cleansed=Central Area",
    "neighbourhood_group_cleansed=Delridge",
    "neighbourhood_group_cleansed=Downtown",
    "neighbourhood_group_cleansed=Interbay",
    "neighbourhood_group_cleansed=Lake City",
    "neighbourhood_group_cleansed=Magnolia",
    "neighbourhood_group_cleansed=Northgate",
    "neighbourhood_group_cleansed=Other neighborhoods",
    "neighbourhood_group_cleansed=Queen Anne",
    "neighbourhood_group_cleansed=Rainier Valley",
    "neighbourhood_group_cleansed=Seward Park",
    "neighbourhood_group_cleansed=University District",
    "neighbourhood_group_cleansed=West Seattle",
]

def loadFeatureNames(path=None):
    if path is not None and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        if len(names) == 48:
            return names
    return list(defaultFeatureNames)

def loadX(path, featureNames=None):
    # read the number table from a .X file
    names = featureNames or defaultFeatureNames
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append([float(tok) for tok in stripped.split()])
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise ValueError(
            f"Expected {len(names)} columns in {path}, got shape {arr.shape}"
        )
    return pd.DataFrame(arr, columns=names)

def loadTxt(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f]

def loadRt(path):
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                vals.append(float(stripped))
    return np.asarray(vals, dtype=np.float64)

def loadSplit(dataDir, split):
    # load the X, txt, and RT files (RT only if it exists) for train/dev/test
    base = Path(dataDir)
    featNames = loadFeatureNames(base / "feature_names.txt")
    xDf = loadX(base / f"{split}.X", featNames)
    texts = loadTxt(base / f"{split}.txt")
    if len(xDf) != len(texts):
        raise ValueError(
            f"Row count mismatch in {split}: .X has {len(xDf)}, .txt has {len(texts)}"
        )
    rtPath = base / f"{split}.RT"
    y = loadRt(rtPath) if rtPath.exists() else None
    if y is not None and len(y) != len(xDf):
        raise ValueError(
            f"Row count mismatch in {split}: .X has {len(xDf)}, .RT has {len(y)}"
        )
    return xDf, texts, y

def logMse(yTrueUsd, yPredUsd):
    # average squared error of log prices (guesses below $1 count as $1)
    yTrue = np.asarray(yTrueUsd, dtype=np.float64)
    yPred = np.maximum(np.asarray(yPredUsd, dtype=np.float64), 1.0)
    return float(np.mean((np.log(yTrue) - np.log(yPred)) ** 2))

def logMseFromLog(yTrueLog, yPredLog):
    # same score, but the inputs are already log prices
    yTrue = np.asarray(yTrueLog, dtype=np.float64)
    yPred = np.maximum(np.asarray(yPredLog, dtype=np.float64), 0.0)
    return float(np.mean((yTrue - yPred) ** 2))

def writeRt(path, yPredUsd):
    # write one price per line
    preds = np.maximum(np.asarray(yPredUsd, dtype=np.float64), 1.0)
    outPath = Path(path)
    outPath.parent.mkdir(parents=True, exist_ok=True)
    with open(outPath, "w", encoding="utf-8") as f:
        for val in preds:
            f.write(f"{val:.6f}\n")
