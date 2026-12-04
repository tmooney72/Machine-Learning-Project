"""Make the two plots for the report and save them to figures/."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

repoRoot = Path(__file__).resolve().parent.parent
if str(repoRoot) not in sys.path:
    sys.path.insert(0, str(repoRoot))

resultsDir = repoRoot / "results"
figuresDir = repoRoot / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

def plotTuningAndLearningCurves():
    ridgeDf = pd.read_csv(resultsDir / "sweep_ridge_alpha.csv")
    lcDf = pd.read_csv(resultsDir / "learning_curve.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

    # left plot: how the error changes as we try different settings for the simple text model
    axes[0].plot(ridgeDf["alpha"], ridgeDf["cv_log_mse"], "o-", color="#2563eb", linewidth=2, label="5-Fold Train CV")
    axes[0].plot(ridgeDf["alpha"], ridgeDf["dev_log_mse"], "s--", color="#059669", linewidth=2, label="Dev Set")
    bestIdx = ridgeDf["cv_log_mse"].idxmin()
    bestA = ridgeDf.loc[bestIdx, "alpha"]
    axes[0].axvline(bestA, color="#dc2626", linestyle=":", linewidth=1.5, label=f"Best CV alpha = {bestA:g}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Ridge Regularization (alpha, log scale)")
    axes[0].set_ylabel("Log MSE")
    axes[0].set_title("Ridge TF-IDF + Structured Tuning Curve")
    axes[0].legend(frameon=True, facecolor="white")

    # right plot: how the error drops as the model gets more training listings
    axes[1].plot(lcDf["n_train"], lcDf["cv_log_mse"], "o-", color="#2563eb", linewidth=2, label="5-Fold Train CV")
    axes[1].plot(lcDf["n_train"], lcDf["dev_log_mse"], "s-", color="#ea580c", linewidth=2, label="Dev Set")
    axes[1].axhline(0.1632, color="#dc2626", linestyle="--", linewidth=1.5, label="Instructor Reference (0.1632)")
    axes[1].set_xlabel("Training Set Size (N listings)")
    axes[1].set_ylabel("Log MSE")
    axes[1].set_title("Learning Curve (Stacked CatBoost-D6)")
    axes[1].legend(frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(figuresDir / "tuning_and_learning_curves.png")
    plt.close(fig)

def plotDevResiduals():
    predDf = pd.read_csv(resultsDir / "dev_predictions.csv")
    eaDf = pd.read_csv(resultsDir / "error_analysis.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # left plot: predicted price vs. real price for each dev listing
    isMonthly = predDf["minimum_nights"].fillna(1) >= 28
    axes[0].scatter(
        predDf.loc[~isMonthly, "y_true_log"],
        predDf.loc[~isMonthly, "y_pred_log"],
        s=14, alpha=0.45, color="#2563eb", label=f"Short-term (<28 nights, n={(~isMonthly).sum()})",
    )
    axes[0].scatter(
        predDf.loc[isMonthly, "y_true_log"],
        predDf.loc[isMonthly, "y_pred_log"],
        s=18, alpha=0.65, color="#ea580c", marker="^", label=f"Monthly (>=28 nights, n={isMonthly.sum()})",
    )
    lo = min(predDf["y_true_log"].min(), predDf["y_pred_log"].min()) - 0.1
    hi = max(predDf["y_true_log"].max(), predDf["y_pred_log"].max()) + 0.1
    axes[0].plot([lo, hi], [lo, hi], "k--", linewidth=1.4, label="Ideal (y = x)")

    mse = float(predDf["sq_err_log"].mean())
    r2 = 1.0 - mse / float(np.var(predDf["y_true_log"]))
    axes[0].set_title(f"Dev Predicted vs. Actual ln(Price)\n(Log MSE = {mse:.4f}, R² = {r2:.3f})")
    axes[0].set_xlabel("Actual ln(Price)")
    axes[0].set_ylabel("Predicted ln(Price)")
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    # right plot: average error for cheap, mid-range, and expensive listings
    pt = eaDf[eaDf["slice_type"] == "price_tier_usd"].copy()
    labels = ["≤$75", "$75–150", "$150–250", "$250–400", "$400–750", ">$750"]
    if len(pt) == len(labels):
        pt["label"] = labels
    else:
        pt["label"] = pt["slice_value"]

    x = np.arange(len(pt))
    bars = axes[1].bar(x, pt["mean_log_mse"], color="#0284c7", alpha=0.85, edgecolor="white")
    for bar, (_, row) in zip(bars, pt.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            row["mean_log_mse"] + 0.03,
            f"{row['mean_log_mse']:.2f}\n(n={int(row['count'])})",
            ha="center", va="bottom", fontsize=8.5,
        )
    axes[1].axhline(mse, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Overall Dev MSE ({mse:.4f})")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pt["label"], rotation=20, ha="right")
    axes[1].set_ylabel("Mean Log MSE")
    axes[1].set_ylim(0, pt["mean_log_mse"].max() * 1.24)
    axes[1].set_title("Dev Error Concentration by True Price Tier")
    axes[1].legend(loc="upper left", frameon=True, facecolor="white")
    axes[1].grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(figuresDir / "dev_residuals.png")
    plt.close(fig)

def main():
    figuresDir.mkdir(parents=True, exist_ok=True)
    plotTuningAndLearningCurves()
    plotDevResiduals()
    print(f"Generated report figures in {figuresDir}/:")
    for p in sorted(figuresDir.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
