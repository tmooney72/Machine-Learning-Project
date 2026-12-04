"""Helper functions for loading data, computing log MSE, and saving predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data/task12_airbnb_seattle")

# default column names from feature_names.txt
FEATURE_NAMES = [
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

def load_feature_names(path=None):
    if path is not None and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        if len(names) == 48:
            return names
    return list(FEATURE_NAMES)

def load_x(path, feature_names=None):
    # read numeric .X file
    names = feature_names or FEATURE_NAMES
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

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f]

def load_rt(path):
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                vals.append(float(stripped))
    return np.asarray(vals, dtype=np.float64)

def load_split(data_dir, split):
    # load X, txt, and RT (if it exists) for train/dev/test
    base = Path(data_dir)
    feat_names = load_feature_names(base / "feature_names.txt")
    X_df = load_x(base / f"{split}.X", feat_names)
    texts = load_txt(base / f"{split}.txt")
    if len(X_df) != len(texts):
        raise ValueError(
            f"Row count mismatch in {split}: .X has {len(X_df)}, .txt has {len(texts)}"
        )
    rt_path = base / f"{split}.RT"
    y = load_rt(rt_path) if rt_path.exists() else None
    if y is not None and len(y) != len(X_df):
        raise ValueError(
            f"Row count mismatch in {split}: .X has {len(X_df)}, .RT has {len(y)}"
        )
    return X_df, texts, y

def log_mse(y_true_usd, y_pred_usd):
    # log MSE metric (clip predictions at $1)
    y_true = np.asarray(y_true_usd, dtype=np.float64)
    y_pred = np.maximum(np.asarray(y_pred_usd, dtype=np.float64), 1.0)
    return float(np.mean((np.log(y_true) - np.log(y_pred)) ** 2))

def log_mse_from_log(y_true_log, y_pred_log):
    # same metric using log prices
    y_true = np.asarray(y_true_log, dtype=np.float64)
    y_pred = np.maximum(np.asarray(y_pred_log, dtype=np.float64), 0.0)
    return float(np.mean((y_true - y_pred) ** 2))

def write_rt(path, y_pred_usd):
    # write one price per line
    preds = np.maximum(np.asarray(y_pred_usd, dtype=np.float64), 1.0)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for val in preds:
            f.write(f"{val:.6f}\n")
