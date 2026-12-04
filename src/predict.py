"""Run a saved model on .X and .txt inputs and write predictions to .RT."""

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_rt, load_txt, load_x, log_mse, write_rt

warnings.filterwarnings("ignore")

DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "submission_model.joblib"

def main():
    parser = argparse.ArgumentParser(
        description="Predict Airbnb Seattle nightly prices using a saved model."
    )
    parser.add_argument("--x", type=Path, required=True, help="Path to input .X file.")
    parser.add_argument("--txt", type=Path, required=True, help="Path to input .txt file.")
    parser.add_argument("--out", type=Path, required=True, help="Path to output .RT file.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved joblib model (default: models/submission_model.joblib).",
    )
    parser.add_argument(
        "--eval-rt",
        type=Path,
        default=None,
        help="Optional ground-truth .RT file to compute and report log MSE.",
    )
    args = parser.parse_args()

    t0 = time.time()
    if not args.model.exists():
        raise FileNotFoundError(f"Saved model not found: {args.model}")

    model = joblib.load(args.model)
    X_raw = load_x(args.x)
    texts = load_txt(args.txt)
    if len(X_raw) != len(texts):
        raise ValueError(
            f"Input row mismatch: {args.x} has {len(X_raw)} rows, {args.txt} has {len(texts)} lines."
        )

    preds_usd = model.predict(X_raw, texts)
    if len(preds_usd) != len(X_raw) or not np.all(np.isfinite(preds_usd)):
        raise RuntimeError("Invalid predictions produced (length mismatch or non-finite values).")

    write_rt(args.out, preds_usd)
    elapsed = time.time() - t0
    print(
        f"Wrote {len(preds_usd)} predictions to {args.out} in {elapsed:.2f}s "
        f"(min=${preds_usd.min():.2f}, median=${np.median(preds_usd):.2f}, max=${preds_usd.max():.2f})."
    )

    if args.eval_rt is not None:
        y_true = load_rt(args.eval_rt)
        score = log_mse(y_true, preds_usd)
        print(f"Evaluated against {args.eval_rt}: Log MSE = {score:.5f}")

if __name__ == "__main__":
    main()
