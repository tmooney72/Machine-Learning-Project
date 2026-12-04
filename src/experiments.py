"""Run model comparisons, hyperparameter sweeps, learning curve, and dev error analysis."""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

repoRoot = Path(__file__).resolve().parent.parent
if str(repoRoot) not in sys.path:
    sys.path.insert(0, str(repoRoot))

from src.data import defaultDataDir, loadSplit, logMse, logMseFromLog
from src.features import OOFMetaFeatureBuilder, buildTabularFeatures
from src.models import (
    StackedAirbnbEnsemble,
    prepareCatboostFrame,
    prepareNumericFrame,
)

warnings.filterwarnings("ignore")

resultsDir = Path("results")
SEED = 471

def buildTfidfViews(trTitles, trDescs, vaTitles, vaDescs):
    vecTw = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    vecTc = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=25000,
        sublinear_tf=True,
    )
    vecDw = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=35000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    vecDc = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=5,
        max_features=30000,
        sublinear_tf=True,
    )
    xTr = sparse.hstack(
        [
            vecTw.fit_transform(trTitles) * 1.4,
            vecTc.fit_transform(trTitles) * 1.1,
            vecDw.fit_transform(trDescs),
            vecDc.fit_transform(trDescs) * 0.8,
        ],
        format="csr",
    )
    xVa = sparse.hstack(
        [
            vecTw.transform(vaTitles) * 1.4,
            vecTc.transform(vaTitles) * 1.1,
            vecDw.transform(vaDescs),
            vecDc.transform(vaDescs) * 0.8,
        ],
        format="csr",
    )
    return xTr, xVa

def runExperiments(dataDir=defaultDataDir):
    resultsDir.mkdir(parents=True, exist_ok=True)
    tStart = time.time()

    print("Loading train and dev splits...")
    xTrRaw, txtTr, yTr = loadSplit(dataDir, "train")
    xDevRaw, txtDev, yDev = loadSplit(dataDir, "dev")
    yTrLog = np.log(yTr)
    yDevLog = np.log(yDev)

    print("Building deterministic tabular + regex text features...")
    tabTr, titlesTr, descsTr = buildTabularFeatures(xTrRaw, txtTr)
    tabDev, titlesDev, descsDev = buildTabularFeatures(xDevRaw, txtDev)
    print(f"  Train tabular shape: {tabTr.shape}, Dev tabular shape: {tabDev.shape}")

    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    splits5 = list(kf5.split(tabTr))

    comparisonRows = []

    def record(name, family, cvMse, devMse, notes=""):
        print(f"  {name:44s} | 5-fold CV={cvMse:.5f} | Dev={devMse:.5f}")
        comparisonRows.append(
            {
                "model": name,
                "family": family,
                "cv_log_mse": cvMse,
                "dev_log_mse": devMse,
                "notes": notes,
            }
        )

    # 1. simplest guess: the average log price
    print("\n[1/7] Baseline: Geometric mean")
    oofBase = np.zeros(len(yTrLog))
    for trI, vaI in splits5:
        oofBase[vaI] = np.mean(yTrLog[trI])
    devBase = np.full(len(yDevLog), float(np.mean(yTrLog)))
    record(
        "Baseline (Geometric Mean)",
        "Baseline",
        logMseFromLog(yTrLog, oofBase),
        logMseFromLog(yDevLog, devBase),
        f"exp(mean(ln y)) = ${np.exp(np.mean(yTrLog)):.2f}",
    )

    # 2. ridge (a linear model) on the raw number columns
    print("\n[2/7] Ridge on Raw Structured Features Only")
    xTrRawClean = xTrRaw.copy()
    xDevRawClean = xDevRaw.copy()
    xTrRawClean["maximum_nights"] = np.clip(xTrRawClean["maximum_nights"], 0.0, 1125.0)
    xDevRawClean["maximum_nights"] = np.clip(xDevRawClean["maximum_nights"], 0.0, 1125.0)
    rawActive = [c for c in xTrRawClean.columns if not xTrRawClean[c].isna().all()]
    bestARaw, bestCvRaw = None, 1e9
    for alpha in [1.0, 5.0, 15.0, 50.0, 150.0]:
        oof = np.zeros(len(yTrLog))
        for trI, vaI in splits5:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=alpha, random_state=SEED)),
                ]
            )
            pipe.fit(xTrRawClean.iloc[trI][rawActive], yTrLog[trI])
            oof[vaI] = pipe.predict(xTrRawClean.iloc[vaI][rawActive])
        cvM = logMseFromLog(yTrLog, oof)
        if cvM < bestCvRaw:
            bestCvRaw, bestARaw = cvM, alpha

    pipeRaw = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=bestARaw, random_state=SEED)),
        ]
    ).fit(xTrRawClean[rawActive], yTrLog)
    devPredRaw = pipeRaw.predict(xDevRawClean[rawActive])
    record(
        "Ridge (Raw Structured Only)",
        "Linear",
        bestCvRaw,
        logMseFromLog(yDevLog, devPredRaw),
        f"48 raw cols (max_nights clipped), alpha={bestARaw}",
    )

    # 3. ridge on our added columns plus words pulled from the text
    print("\n[3/7] Ridge on Engineered Structured + Regex Text")
    engCols = [
        c
        for c in tabTr.columns
        if c != "host_sig_code" and not tabTr[c].isna().all()
    ]
    bestAEng, bestCvEng = None, 1e9
    for alpha in [10.0, 30.0, 100.0, 300.0]:
        oof = np.zeros(len(yTrLog))
        for trI, vaI in splits5:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=alpha, random_state=SEED)),
                ]
            )
            pipe.fit(tabTr.iloc[trI][engCols], yTrLog[trI])
            oof[vaI] = pipe.predict(tabTr.iloc[vaI][engCols])
        cvM = logMseFromLog(yTrLog, oof)
        if cvM < bestCvEng:
            bestCvEng, bestAEng = cvM, alpha

    pipeEng = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=bestAEng, random_state=SEED)),
        ]
    ).fit(tabTr[engCols], yTrLog)
    devPredEng = pipeEng.predict(tabDev[engCols])
    record(
        "Ridge (Structured + Regex Text)",
        "Linear",
        bestCvEng,
        logMseFromLog(yDevLog, devPredEng),
        f"{len(engCols)} engineered cols, alpha={bestAEng}",
    )

    # 4. try many ridge alpha (penalty strength) values with TF-IDF word scores
    print("\n[4/7] Ridge on Multi-View TF-IDF + Structured (Alpha Sweep)")
    alphas = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0]
    # build each fold's features once so trying each alpha is faster
    foldTfidfData = []
    for trI, vaI in splits5:
        xTxtTr, xTxtVa = buildTfidfViews(
            [titlesTr[i] for i in trI],
            [descsTr[i] for i in trI],
            [titlesTr[i] for i in vaI],
            [descsTr[i] for i in vaI],
        )
        tp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        xTTr = np.clip(tp.fit_transform(tabTr.iloc[trI][engCols]), -8.0, 8.0) * 0.25
        xTVa = np.clip(tp.transform(tabTr.iloc[vaI][engCols]), -8.0, 8.0) * 0.25
        foldTfidfData.append(
            (
                trI,
                vaI,
                sparse.hstack([xTxtTr, sparse.csr_matrix(xTTr)], format="csr"),
                sparse.hstack([xTxtVa, sparse.csr_matrix(xTVa)], format="csr"),
            )
        )

    xTxtFullTr, xTxtFullDev = buildTfidfViews(
        titlesTr, descsTr, titlesDev, descsDev
    )
    tpFull = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    xTFullTr = np.clip(tpFull.fit_transform(tabTr[engCols]), -8.0, 8.0) * 0.25
    xTFullDev = np.clip(tpFull.transform(tabDev[engCols]), -8.0, 8.0) * 0.25
    xAllFullTr = sparse.hstack([xTxtFullTr, sparse.csr_matrix(xTFullTr)], format="csr")
    xAllFullDev = sparse.hstack([xTxtFullDev, sparse.csr_matrix(xTFullDev)], format="csr")

    ridgeSweepRows = []
    bestATfidf, bestCvTfidf, bestDevTfidf = None, 1e9, None
    for alpha in alphas:
        oof = np.zeros(len(yTrLog))
        for trI, vaI, xfTr, xfVa in foldTfidfData:
            oof[vaI] = Ridge(alpha=alpha, random_state=SEED).fit(xfTr, yTrLog[trI]).predict(xfVa)
        cvM = logMseFromLog(yTrLog, oof)
        devP = Ridge(alpha=alpha, random_state=SEED).fit(xAllFullTr, yTrLog).predict(xAllFullDev)
        devM = logMseFromLog(yDevLog, devP)
        ridgeSweepRows.append({"alpha": alpha, "cv_log_mse": cvM, "dev_log_mse": devM})
        if cvM < bestCvTfidf:
            bestCvTfidf, bestATfidf, bestDevTfidf = cvM, alpha, devM
    pd.DataFrame(ridgeSweepRows).to_csv(resultsDir / "sweep_ridge_alpha.csv", index=False)
    record(
        "Ridge (Multi-View TF-IDF + Engineered)",
        "Linear + Text",
        bestCvTfidf,
        bestDevTfidf,
        f"word+char TF-IDF, best CV alpha={bestATfidf}",
    )

    # ridge on TF-IDF text alone
    oofTxtOnly = np.zeros(len(yTrLog))
    for trI, vaI in splits5:
        xTxtTr, xTxtVa = buildTfidfViews(
            [titlesTr[i] for i in trI],
            [descsTr[i] for i in trI],
            [titlesTr[i] for i in vaI],
            [descsTr[i] for i in vaI],
        )
        oofTxtOnly[vaI] = Ridge(alpha=3.0, random_state=SEED).fit(xTxtTr, yTrLog[trI]).predict(xTxtVa)
    devTxtOnly = Ridge(alpha=3.0, random_state=SEED).fit(xTxtFullTr, yTrLog).predict(xTxtFullDev)
    record(
        "Ridge (TF-IDF Text Only)",
        "Linear + Text",
        logMseFromLog(yTrLog, oofTxtOnly),
        logMseFromLog(yDevLog, devTxtOnly),
        "title+desc word+char TF-IDF only",
    )

    # 5. tree models on their own (not combined)
    print("\n[5/7] Tree Models on Engineered Structured + Regex Text (No Stacking)")
    numTrNoMeta = prepareNumericFrame(tabTr)[engCols].to_numpy(dtype=np.float64)
    numDevNoMeta = prepareNumericFrame(tabDev)[engCols].to_numpy(dtype=np.float64)

    # HistGBDT (gradient boosted trees)
    oofHgbRaw = np.zeros(len(yTrLog))
    devHgbRawFolds = []
    for fold, (trI, vaI) in enumerate(splits5):
        m = HistGradientBoostingRegressor(
            max_iter=800,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=5.0,
            max_features=0.6,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=40,
            random_state=SEED + fold,
        )
        m.fit(numTrNoMeta[trI], yTrLog[trI])
        oofHgbRaw[vaI] = m.predict(numTrNoMeta[vaI])
        devHgbRawFolds.append(m.predict(numDevNoMeta))
    record(
        "HistGBDT (Structured + Regex Text)",
        "GBDT",
        logMseFromLog(yTrLog, oofHgbRaw),
        logMseFromLog(yDevLog, np.mean(devHgbRawFolds, axis=0)),
        "leaf-wise histogram GBDT, no TF-IDF/OOF",
    )

    # CatBoost
    cbTrNoMeta, catCols = prepareCatboostFrame(tabTr)
    cbDevNoMeta, _ = prepareCatboostFrame(tabDev)
    oofCbRaw = np.zeros(len(yTrLog))
    devCbRawFolds = []
    for fold, (trI, vaI) in enumerate(splits5):
        cb = CatBoostRegressor(
            iterations=2500,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=6.0,
            subsample=0.8,
            random_seed=SEED + fold,
            thread_count=-1,
            verbose=0,
        )
        cb.fit(
            cbTrNoMeta.iloc[trI],
            yTrLog[trI],
            cat_features=catCols,
            eval_set=(cbTrNoMeta.iloc[vaI], yTrLog[vaI]),
            early_stopping_rounds=100,
            verbose=False,
        )
        oofCbRaw[vaI] = cb.predict(cbTrNoMeta.iloc[vaI])
        devCbRawFolds.append(cb.predict(cbDevNoMeta))
    record(
        "CatBoost (Structured + Regex + Cat)",
        "GBDT",
        logMseFromLog(yTrLog, oofCbRaw),
        logMseFromLog(yDevLog, np.mean(devCbRawFolds, axis=0)),
        "native categoricals, no TF-IDF/OOF",
    )

    # 6. first-layer helper predictions and tree setting searches
    print("\n[6/7] Building 10-Fold OOF Meta-Features & Tuning Stacked Models")
    kf10 = KFold(n_splits=10, shuffle=True, random_state=SEED)
    splits10 = list(kf10.split(tabTr))
    metaBuilder = OOFMetaFeatureBuilder(
        svdComponents=48, randomState=SEED, includeSvr=True
    )
    metaTr = metaBuilder.fitTransformOof(
        tabTr, titlesTr, descsTr, yTrLog, splits10
    )
    metaDev = metaBuilder.transform(tabDev, titlesDev, descsDev)

    # SVR on its own
    record(
        "RBF SVR (Quantile Tabular + SVD-48)",
        "Kernel + Text",
        logMseFromLog(yTrLog, metaTr["meta_svr_svd_tab"].to_numpy()),
        logMseFromLog(yDevLog, metaDev["meta_svr_svd_tab"].to_numpy()),
        "C=2.0, eps=0.04, 10-fold OOF vs full-train",
    )

    cbTrFull, _ = prepareCatboostFrame(tabTr, metaTr)
    cbDevFull, _ = prepareCatboostFrame(tabDev, metaDev)
    numTrFullDf = prepareNumericFrame(tabTr, metaTr)
    activeFullCols = [c for c in numTrFullDf.columns if not numTrFullDf[c].isna().all()]
    xNumTrFull = numTrFullDf[activeFullCols].to_numpy(dtype=np.float64)
    xNumDevFull = prepareNumericFrame(tabDev, metaDev)[activeFullCols].to_numpy(dtype=np.float64)

    # try CatBoost depth and l2 (penalty) values
    bagKf5 = KFold(n_splits=5, shuffle=True, random_state=SEED + 100)
    bagSplits5 = list(bagKf5.split(tabTr))

    cbSweepRows = []
    for depth in [4, 6, 8]:
        for l2 in [3.0, 6.0, 12.0]:
            oofP = np.zeros(len(yTrLog))
            devPs = []
            for fold, (trI, vaI) in enumerate(bagSplits5):
                cb = CatBoostRegressor(
                    iterations=1800,
                    learning_rate=0.035,
                    depth=depth,
                    l2_leaf_reg=l2,
                    subsample=0.8,
                    random_seed=SEED + fold,
                    thread_count=-1,
                    verbose=0,
                )
                cb.fit(
                    cbTrFull.iloc[trI],
                    yTrLog[trI],
                    cat_features=catCols,
                    eval_set=(cbTrFull.iloc[vaI], yTrLog[vaI]),
                    early_stopping_rounds=100,
                    verbose=False,
                )
                oofP[vaI] = cb.predict(cbTrFull.iloc[vaI])
                devPs.append(cb.predict(cbDevFull))
            cvM = logMseFromLog(yTrLog, oofP)
            devM = logMseFromLog(yDevLog, np.mean(devPs, axis=0))
            print(f"    CatBoost sweep depth={depth} l2={l2:4.1f} -> CV={cvM:.5f}, Dev={devM:.5f}")
            cbSweepRows.append(
                {"depth": depth, "l2_leaf_reg": l2, "cv_log_mse": cvM, "dev_log_mse": devM}
            )
    pd.DataFrame(cbSweepRows).to_csv(resultsDir / "sweep_catboost.csv", index=False)

    # try HistGBDT leaf counts and l2 (penalty) values
    hgbSweepRows = []
    for leaves in [15, 31, 63]:
        for l2 in [1.0, 5.0, 15.0]:
            oofP = np.zeros(len(yTrLog))
            devPs = []
            for fold, (trI, vaI) in enumerate(bagSplits5):
                m = HistGradientBoostingRegressor(
                    max_iter=1000,
                    learning_rate=0.03,
                    max_leaf_nodes=leaves,
                    min_samples_leaf=25,
                    l2_regularization=l2,
                    max_features=0.6,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=40,
                    random_state=SEED + fold,
                )
                m.fit(xNumTrFull[trI], yTrLog[trI])
                oofP[vaI] = m.predict(xNumTrFull[vaI])
                devPs.append(m.predict(xNumDevFull))
            cvM = logMseFromLog(yTrLog, oofP)
            devM = logMseFromLog(yDevLog, np.mean(devPs, axis=0))
            print(f"    HistGBDT sweep leaves={leaves:2d} l2={l2:4.1f} -> CV={cvM:.5f}, Dev={devM:.5f}")
            hgbSweepRows.append(
                {"max_leaf_nodes": leaves, "l2_regularization": l2, "cv_log_mse": cvM, "dev_log_mse": devM}
            )
    pd.DataFrame(hgbSweepRows).to_csv(resultsDir / "sweep_hgb.csv", index=False)

    # 7. full combined model, trained on train and scored on dev
    print("\n[7/7] Evaluating Full StackedAirbnbEnsemble (Train-only fit -> Dev)")
    cbSweepDf = pd.DataFrame(cbSweepRows)
    bestCb6L2 = float(
        cbSweepDf[cbSweepDf["depth"] == 6].sort_values("cv_log_mse").iloc[0]["l2_leaf_reg"]
    )
    bestCb8L2 = float(
        cbSweepDf[cbSweepDf["depth"] == 8].sort_values("cv_log_mse").iloc[0]["l2_leaf_reg"]
    )
    hgbBestRow = pd.DataFrame(hgbSweepRows).sort_values("cv_log_mse").iloc[0]

    ens = StackedAirbnbEnsemble(
        nOofFolds=10,
        nBagFolds=5,
        svdComponents=48,
        randomState=SEED,
        blendL2Reg=0.005,
        cbD6Params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": bestCb6L2,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        },
        cbD8Params={
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": bestCb8L2,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        },
        cbHuberParams={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": bestCb6L2,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        },
        hgb63Params={
            "max_iter": 1000,
            "learning_rate": 0.03,
            "max_leaf_nodes": int(hgbBestRow["max_leaf_nodes"]),
            "min_samples_leaf": 25,
            "l2_regularization": float(hgbBestRow["l2_regularization"]),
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
    )
    ens.fit(xTrRaw, txtTr, yTr, verbose=True)

    devComps = ens.predictComponentsLog(xDevRaw, txtDev)
    devBlendLog = ens.predictLog(xDevRaw, txtDev)
    devBlendUsd = np.maximum(np.exp(devBlendLog), 1.0)

    compRows = []
    labelMap = {
        "catboost_d6": ("Stacked CatBoost (Depth 6, RMSE)", "Stacked GBDT"),
        "catboost_d8": ("Stacked CatBoost (Depth 8, RMSE)", "Stacked GBDT"),
        "catboost_huber": ("Stacked CatBoost (Depth 6, Centered Huber)", "Stacked GBDT"),
        "hist_gbdt_63": ("Stacked HistGBDT (63 leaves)", "Stacked GBDT"),
        "hist_gbdt_31": ("Stacked HistGBDT (31 leaves)", "Stacked GBDT"),
        "extra_trees": ("Stacked ExtraTrees", "Stacked Bagging"),
        "mlp_compact": ("Stacked Compact MLP", "Stacked Neural"),
    }
    print("\nDev scores of stacked components:")
    for k, predDevK in devComps.items():
        oofM = logMseFromLog(yTrLog, ens.oofPreds_[k])
        devM = logMseFromLog(yDevLog, predDevK)
        w = ens.weights_.get(k, 0.0)
        print(f"  {k:18s} | OOF={oofM:.5f} | Dev={devM:.5f} | Weight={w:.4f}")
        compRows.append(
            {
                "component": k,
                "label": labelMap[k][0],
                "oof_log_mse": oofM,
                "dev_log_mse": devM,
                "blend_weight": w,
            }
        )
        record(labelMap[k][0], labelMap[k][1], oofM, devM, f"weight={w:.3f}")

    oofBlendLog = sum(ens.weights_[k] * ens.oofPreds_[k] for k in ens.weights_)
    oofBlendMse = logMseFromLog(yTrLog, oofBlendLog)
    devBlendMse = logMse(yDev, devBlendUsd)
    record(
        "Final Stacked Ensemble (Weighted Blend)",
        "Ensemble",
        oofBlendMse,
        devBlendMse,
        "OOF-optimized convex blend",
    )

    # save results
    pd.DataFrame(comparisonRows).to_csv(resultsDir / "model_comparison.csv", index=False)
    pd.DataFrame(compRows).to_csv(resultsDir / "ensemble_components.csv", index=False)
    ens.getFeatureImportances().to_csv(resultsDir / "feature_importances.csv", index=False)

    # save best settings
    bestCfg = {
        "best_cb6_l2": bestCb6L2,
        "best_cb8_l2": bestCb8L2,
        "best_hgb_leaves": int(hgbBestRow["max_leaf_nodes"]),
        "best_hgb_l2": float(hgbBestRow["l2_regularization"]),
        "blend_weights": ens.weights_,
        "oof_blend_log_mse": oofBlendMse,
        "dev_blend_log_mse": devBlendMse,
    }
    with open(resultsDir / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(bestCfg, f, indent=2)

    # learning curve (score vs. training set size)
    print("\nComputing learning curve across training set sizes...")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(yTrLog))
    lcRows = []
    for frac in [0.15, 0.30, 0.50, 0.75, 1.0]:
        nSub = int(round(frac * len(yTrLog)))
        subIdx = np.sort(perm[:nSub])
        subTab = tabTr.iloc[subIdx].reset_index(drop=True)
        subT = [titlesTr[i] for i in subIdx]
        subD = [descsTr[i] for i in subIdx]
        subY = yTrLog[subIdx]

        kfSub = KFold(n_splits=5, shuffle=True, random_state=SEED)
        mbSub = OOFMetaFeatureBuilder(svdComponents=48, randomState=SEED, includeSvr=True)
        mSubTr = mbSub.fitTransformOof(subTab, subT, subD, subY, list(kfSub.split(subTab)))
        mSubDev = mbSub.transform(tabDev, titlesDev, descsDev)

        cbSubTr, _ = prepareCatboostFrame(subTab, mSubTr)
        cbSubDev, _ = prepareCatboostFrame(tabDev, mSubDev)
        # CatBoost with 5 folds on this smaller set
        oofSub = np.zeros(nSub)
        devSubPs = []
        for fold, (trI, vaI) in enumerate(kfSub.split(cbSubTr)):
            cb = CatBoostRegressor(
                iterations=2500,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=bestCb6L2,
                subsample=0.8,
                random_seed=SEED + fold,
                thread_count=-1,
                verbose=0,
            )
            cb.fit(
                cbSubTr.iloc[trI],
                subY[trI],
                cat_features=catCols,
                eval_set=(cbSubTr.iloc[vaI], subY[vaI]),
                early_stopping_rounds=100,
                verbose=False,
            )
            oofSub[vaI] = cb.predict(cbSubTr.iloc[vaI])
            devSubPs.append(cb.predict(cbSubDev))
        cvM = logMseFromLog(subY, oofSub)
        devM = logMseFromLog(yDevLog, np.mean(devSubPs, axis=0))
        print(f"  Learning curve frac={frac:4.2f} (n={nSub:4d}) -> CV={cvM:.5f}, Dev={devM:.5f}")
        lcRows.append({"train_fraction": frac, "n_train": nSub, "cv_log_mse": cvM, "dev_log_mse": devM})
    pd.DataFrame(lcRows).to_csv(resultsDir / "learning_curve.csv", index=False)

    # look at where the dev predictions go wrong
    print("\nRunning dev error analysis...")
    residuals = yDevLog - devBlendLog
    sqErr = residuals ** 2
    devErrDf = pd.DataFrame(
        {
            "row_idx": np.arange(len(yDev)),
            "y_true_usd": yDev,
            "y_pred_usd": devBlendUsd,
            "y_true_log": yDevLog,
            "y_pred_log": devBlendLog,
            "residual_log": residuals,
            "sq_err_log": sqErr,
            "abs_err_log": np.abs(residuals),
            "minimum_nights": xDevRaw["minimum_nights"].to_numpy(),
            "host_listings_count": xDevRaw["host_listings_count"].to_numpy(),
            "number_of_reviews": xDevRaw["number_of_reviews"].to_numpy(),
            "bedrooms_eff": tabDev["txt_bedrooms_eff"].to_numpy(),
            "room_type_cat": tabDev["txt_room_type_cat"].to_numpy(),
            "title": titlesDev,
        }
    )
    devErrDf.to_csv(resultsDir / "dev_predictions.csv", index=False)

    # break down errors by price, minimum nights, and review count
    eaRows = []
    priceBins = pd.cut(yDev, [0, 75, 150, 250, 400, 750, 100000])
    for grp, gdf in devErrDf.groupby(priceBins, observed=False):
        eaRows.append(
            {
                "slice_type": "price_tier_usd",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sqErr.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    mnBins = pd.cut(devErrDf["minimum_nights"].fillna(-1), [-2, 0, 2, 6, 27, 35, 1000])
    for grp, gdf in devErrDf.groupby(mnBins, observed=False):
        eaRows.append(
            {
                "slice_type": "minimum_nights",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sqErr.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    revBins = pd.cut(devErrDf["number_of_reviews"], [-1, 0, 5, 30, 100, 10000])
    for grp, gdf in devErrDf.groupby(revBins, observed=False):
        eaRows.append(
            {
                "slice_type": "number_of_reviews",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sqErr.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    pd.DataFrame(eaRows).to_csv(resultsDir / "error_analysis.csv", index=False)

    print("\nTop 10 largest dev residuals:")
    topErr = devErrDf.sort_values("sq_err_log", ascending=False).head(10)
    for _, r in topErr.iterrows():
        print(
            f"  true=${r.y_true_usd:8.2f} pred=${r.y_pred_usd:7.2f} "
            f"sq_err={r.sq_err_log:5.2f} min_n={r.minimum_nights} | {r.title[:70]}"
        )

    print(f"\nAll experiments finished in {time.time() - tStart:.1f}s.")
    print(f"Final Stacked Ensemble Dev Log MSE: {devBlendMse:.5f} (Reference: 0.1632, Baseline: 0.4513)")

if __name__ == "__main__":
    runExperiments()
