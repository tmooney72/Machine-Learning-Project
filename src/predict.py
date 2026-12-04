"""Run a saved model on .X and .txt inputs and write predictions to .RT."""

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np

repoRoot = Path(__file__).resolve().parent.parent
if str(repoRoot) not in sys.path:
    sys.path.insert(0, str(repoRoot))

from src.data import loadRt, loadTxt, loadX, logMse, writeRt

warnings.filterwarnings("ignore")

defaultModelPath = repoRoot / "models" / "submission_model.joblib"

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
        default=defaultModelPath,
        help="Path to saved joblib model (default: models/submission_model.joblib).",
    )
    parser.add_argument(
        "--eval-rt",
        dest="evalRt",
        metavar="EVAL_RT",
        type=Path,
        default=None,
        help="Optional ground-truth .RT file to compute and report log MSE.",
    )
    args = parser.parse_args()

    t0 = time.time()
    if not args.model.exists():
        raise FileNotFoundError(f"Saved model not found: {args.model}")

    model = joblib.load(args.model)
    xRaw = loadX(args.x)
    texts = loadTxt(args.txt)
    if len(xRaw) != len(texts):
        raise ValueError(
            f"Input row mismatch: {args.x} has {len(xRaw)} rows, {args.txt} has {len(texts)} lines."
        )

    predsUsd = model.predict(xRaw, texts)
    if len(predsUsd) != len(xRaw) or not np.all(np.isfinite(predsUsd)):
        raise RuntimeError("Invalid predictions produced (length mismatch or non-finite values).")

    writeRt(args.out, predsUsd)
    elapsed = time.time() - t0
    print(
        f"Wrote {len(predsUsd)} predictions to {args.out} in {elapsed:.2f}s "
        f"(min=${predsUsd.min():.2f}, median=${np.median(predsUsd):.2f}, max=${predsUsd.max():.2f})."
    )

    if args.evalRt is not None:
        yTrue = loadRt(args.evalRt)
        score = logMse(yTrue, predsUsd)
        print(f"Evaluated against {args.evalRt}: Log MSE = {score:.5f}")

if __name__ == "__main__":
    main()
