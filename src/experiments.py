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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import DEFAULT_DATA_DIR, load_split, log_mse, log_mse_from_log
from src.features import OOFMetaFeatureBuilder, build_tabular_features
from src.models import (
    StackedAirbnbEnsemble,
    prepare_catboost_frame,
    prepare_numeric_frame,
)

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("results")
SEED = 471

def _build_tfidf_views(tr_titles, tr_descs, va_titles, va_descs):
    vec_tw = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    vec_tc = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=25000,
        sublinear_tf=True,
    )
    vec_dw = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=35000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    vec_dc = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=5,
        max_features=30000,
        sublinear_tf=True,
    )
    X_tr = sparse.hstack(
        [
            vec_tw.fit_transform(tr_titles) * 1.4,
            vec_tc.fit_transform(tr_titles) * 1.1,
            vec_dw.fit_transform(tr_descs),
            vec_dc.fit_transform(tr_descs) * 0.8,
        ],
        format="csr",
    )
    X_va = sparse.hstack(
        [
            vec_tw.transform(va_titles) * 1.4,
            vec_tc.transform(va_titles) * 1.1,
            vec_dw.transform(va_descs),
            vec_dc.transform(va_descs) * 0.8,
        ],
        format="csr",
    )
    return X_tr, X_va

def run_experiments(data_dir=DEFAULT_DATA_DIR):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("Loading train and dev splits...")
    X_tr_raw, txt_tr, y_tr = load_split(data_dir, "train")
    X_dev_raw, txt_dev, y_dev = load_split(data_dir, "dev")
    y_tr_log = np.log(y_tr)
    y_dev_log = np.log(y_dev)

    print("Building deterministic tabular + regex text features...")
    tab_tr, titles_tr, descs_tr = build_tabular_features(X_tr_raw, txt_tr)
    tab_dev, titles_dev, descs_dev = build_tabular_features(X_dev_raw, txt_dev)
    print(f"  Train tabular shape: {tab_tr.shape}, Dev tabular shape: {tab_dev.shape}")

    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    splits5 = list(kf5.split(tab_tr))

    comparison_rows = []

    def record(name, family, cv_mse, dev_mse, notes=""):
        print(f"  {name:44s} | 5-fold CV={cv_mse:.5f} | Dev={dev_mse:.5f}")
        comparison_rows.append(
            {
                "model": name,
                "family": family,
                "cv_log_mse": cv_mse,
                "dev_log_mse": dev_mse,
                "notes": notes,
            }
        )

    # 1. baseline (mean of log price)
    print("\n[1/7] Baseline: Geometric mean")
    oof_base = np.zeros(len(y_tr_log))
    for tr_i, va_i in splits5:
        oof_base[va_i] = np.mean(y_tr_log[tr_i])
    dev_base = np.full(len(y_dev_log), float(np.mean(y_tr_log)))
    record(
        "Baseline (Geometric Mean)",
        "Baseline",
        log_mse_from_log(y_tr_log, oof_base),
        log_mse_from_log(y_dev_log, dev_base),
        f"exp(mean(ln y)) = ${np.exp(np.mean(y_tr_log)):.2f}",
    )

    # 2. ridge on raw numeric features
    print("\n[2/7] Ridge on Raw Structured Features Only")
    X_tr_raw_clean = X_tr_raw.copy()
    X_dev_raw_clean = X_dev_raw.copy()
    X_tr_raw_clean["maximum_nights"] = np.clip(X_tr_raw_clean["maximum_nights"], 0.0, 1125.0)
    X_dev_raw_clean["maximum_nights"] = np.clip(X_dev_raw_clean["maximum_nights"], 0.0, 1125.0)
    raw_active = [c for c in X_tr_raw_clean.columns if not X_tr_raw_clean[c].isna().all()]
    best_a_raw, best_cv_raw = None, 1e9
    for alpha in [1.0, 5.0, 15.0, 50.0, 150.0]:
        oof = np.zeros(len(y_tr_log))
        for tr_i, va_i in splits5:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=alpha, random_state=SEED)),
                ]
            )
            pipe.fit(X_tr_raw_clean.iloc[tr_i][raw_active], y_tr_log[tr_i])
            oof[va_i] = pipe.predict(X_tr_raw_clean.iloc[va_i][raw_active])
        cv_m = log_mse_from_log(y_tr_log, oof)
        if cv_m < best_cv_raw:
            best_cv_raw, best_a_raw = cv_m, alpha

    pipe_raw = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=best_a_raw, random_state=SEED)),
        ]
    ).fit(X_tr_raw_clean[raw_active], y_tr_log)
    dev_pred_raw = pipe_raw.predict(X_dev_raw_clean[raw_active])
    record(
        "Ridge (Raw Structured Only)",
        "Linear",
        best_cv_raw,
        log_mse_from_log(y_dev_log, dev_pred_raw),
        f"48 raw cols (max_nights clipped), alpha={best_a_raw}",
    )

    # 3. ridge on engineered + regex text features
    print("\n[3/7] Ridge on Engineered Structured + Regex Text")
    eng_cols = [
        c
        for c in tab_tr.columns
        if c != "host_sig_code" and not tab_tr[c].isna().all()
    ]
    best_a_eng, best_cv_eng = None, 1e9
    for alpha in [10.0, 30.0, 100.0, 300.0]:
        oof = np.zeros(len(y_tr_log))
        for tr_i, va_i in splits5:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=alpha, random_state=SEED)),
                ]
            )
            pipe.fit(tab_tr.iloc[tr_i][eng_cols], y_tr_log[tr_i])
            oof[va_i] = pipe.predict(tab_tr.iloc[va_i][eng_cols])
        cv_m = log_mse_from_log(y_tr_log, oof)
        if cv_m < best_cv_eng:
            best_cv_eng, best_a_eng = cv_m, alpha

    pipe_eng = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=best_a_eng, random_state=SEED)),
        ]
    ).fit(tab_tr[eng_cols], y_tr_log)
    dev_pred_eng = pipe_eng.predict(tab_dev[eng_cols])
    record(
        "Ridge (Structured + Regex Text)",
        "Linear",
        best_cv_eng,
        log_mse_from_log(y_dev_log, dev_pred_eng),
        f"{len(eng_cols)} engineered cols, alpha={best_a_eng}",
    )

    # 4. ridge alpha sweep with TF-IDF
    print("\n[4/7] Ridge on Multi-View TF-IDF + Structured (Alpha Sweep)")
    alphas = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0]
    # build fold features once so the alpha loop is faster
    fold_tfidf_data = []
    for tr_i, va_i in splits5:
        X_txt_tr, X_txt_va = _build_tfidf_views(
            [titles_tr[i] for i in tr_i],
            [descs_tr[i] for i in tr_i],
            [titles_tr[i] for i in va_i],
            [descs_tr[i] for i in va_i],
        )
        tp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        X_t_tr = np.clip(tp.fit_transform(tab_tr.iloc[tr_i][eng_cols]), -8.0, 8.0) * 0.25
        X_t_va = np.clip(tp.transform(tab_tr.iloc[va_i][eng_cols]), -8.0, 8.0) * 0.25
        fold_tfidf_data.append(
            (
                tr_i,
                va_i,
                sparse.hstack([X_txt_tr, sparse.csr_matrix(X_t_tr)], format="csr"),
                sparse.hstack([X_txt_va, sparse.csr_matrix(X_t_va)], format="csr"),
            )
        )

    X_txt_full_tr, X_txt_full_dev = _build_tfidf_views(
        titles_tr, descs_tr, titles_dev, descs_dev
    )
    tp_full = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_t_full_tr = np.clip(tp_full.fit_transform(tab_tr[eng_cols]), -8.0, 8.0) * 0.25
    X_t_full_dev = np.clip(tp_full.transform(tab_dev[eng_cols]), -8.0, 8.0) * 0.25
    X_all_full_tr = sparse.hstack([X_txt_full_tr, sparse.csr_matrix(X_t_full_tr)], format="csr")
    X_all_full_dev = sparse.hstack([X_txt_full_dev, sparse.csr_matrix(X_t_full_dev)], format="csr")

    ridge_sweep_rows = []
    best_a_tfidf, best_cv_tfidf, best_dev_tfidf = None, 1e9, None
    for alpha in alphas:
        oof = np.zeros(len(y_tr_log))
        for tr_i, va_i, Xf_tr, Xf_va in fold_tfidf_data:
            oof[va_i] = Ridge(alpha=alpha, random_state=SEED).fit(Xf_tr, y_tr_log[tr_i]).predict(Xf_va)
        cv_m = log_mse_from_log(y_tr_log, oof)
        dev_p = Ridge(alpha=alpha, random_state=SEED).fit(X_all_full_tr, y_tr_log).predict(X_all_full_dev)
        dev_m = log_mse_from_log(y_dev_log, dev_p)
        ridge_sweep_rows.append({"alpha": alpha, "cv_log_mse": cv_m, "dev_log_mse": dev_m})
        if cv_m < best_cv_tfidf:
            best_cv_tfidf, best_a_tfidf, best_dev_tfidf = cv_m, alpha, dev_m
    pd.DataFrame(ridge_sweep_rows).to_csv(RESULTS_DIR / "sweep_ridge_alpha.csv", index=False)
    record(
        "Ridge (Multi-View TF-IDF + Engineered)",
        "Linear + Text",
        best_cv_tfidf,
        best_dev_tfidf,
        f"word+char TF-IDF, best CV alpha={best_a_tfidf}",
    )

    # text-only TF-IDF ridge
    oof_txt_only = np.zeros(len(y_tr_log))
    for tr_i, va_i in splits5:
        X_txt_tr, X_txt_va = _build_tfidf_views(
            [titles_tr[i] for i in tr_i],
            [descs_tr[i] for i in tr_i],
            [titles_tr[i] for i in va_i],
            [descs_tr[i] for i in va_i],
        )
        oof_txt_only[va_i] = Ridge(alpha=3.0, random_state=SEED).fit(X_txt_tr, y_tr_log[tr_i]).predict(X_txt_va)
    dev_txt_only = Ridge(alpha=3.0, random_state=SEED).fit(X_txt_full_tr, y_tr_log).predict(X_txt_full_dev)
    record(
        "Ridge (TF-IDF Text Only)",
        "Linear + Text",
        log_mse_from_log(y_tr_log, oof_txt_only),
        log_mse_from_log(y_dev_log, dev_txt_only),
        "title+desc word+char TF-IDF only",
    )

    # 5. tree models without stacking
    print("\n[5/7] Tree Models on Engineered Structured + Regex Text (No Stacking)")
    num_tr_no_meta = prepare_numeric_frame(tab_tr)[eng_cols].to_numpy(dtype=np.float64)
    num_dev_no_meta = prepare_numeric_frame(tab_dev)[eng_cols].to_numpy(dtype=np.float64)

    # HistGBDT
    oof_hgb_raw = np.zeros(len(y_tr_log))
    dev_hgb_raw_folds = []
    for fold, (tr_i, va_i) in enumerate(splits5):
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
        m.fit(num_tr_no_meta[tr_i], y_tr_log[tr_i])
        oof_hgb_raw[va_i] = m.predict(num_tr_no_meta[va_i])
        dev_hgb_raw_folds.append(m.predict(num_dev_no_meta))
    record(
        "HistGBDT (Structured + Regex Text)",
        "GBDT",
        log_mse_from_log(y_tr_log, oof_hgb_raw),
        log_mse_from_log(y_dev_log, np.mean(dev_hgb_raw_folds, axis=0)),
        "leaf-wise histogram GBDT, no TF-IDF/OOF",
    )

    # CatBoost
    cb_tr_no_meta, cat_cols = prepare_catboost_frame(tab_tr)
    cb_dev_no_meta, _ = prepare_catboost_frame(tab_dev)
    oof_cb_raw = np.zeros(len(y_tr_log))
    dev_cb_raw_folds = []
    for fold, (tr_i, va_i) in enumerate(splits5):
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
            cb_tr_no_meta.iloc[tr_i],
            y_tr_log[tr_i],
            cat_features=cat_cols,
            eval_set=(cb_tr_no_meta.iloc[va_i], y_tr_log[va_i]),
            early_stopping_rounds=100,
            verbose=False,
        )
        oof_cb_raw[va_i] = cb.predict(cb_tr_no_meta.iloc[va_i])
        dev_cb_raw_folds.append(cb.predict(cb_dev_no_meta))
    record(
        "CatBoost (Structured + Regex + Cat)",
        "GBDT",
        log_mse_from_log(y_tr_log, oof_cb_raw),
        log_mse_from_log(y_dev_log, np.mean(dev_cb_raw_folds, axis=0)),
        "native categoricals, no TF-IDF/OOF",
    )

    # 6. level-1 meta-features and tree sweeps
    print("\n[6/7] Building 10-Fold OOF Meta-Features & Tuning Stacked Models")
    kf10 = KFold(n_splits=10, shuffle=True, random_state=SEED)
    splits10 = list(kf10.split(tab_tr))
    meta_builder = OOFMetaFeatureBuilder(
        svd_components=48, random_state=SEED, include_svr=True
    )
    meta_tr = meta_builder.fit_transform_oof(
        tab_tr, titles_tr, descs_tr, y_tr_log, splits10
    )
    meta_dev = meta_builder.transform(tab_dev, titles_dev, descs_dev)

    # standalone SVR
    record(
        "RBF SVR (Quantile Tabular + SVD-48)",
        "Kernel + Text",
        log_mse_from_log(y_tr_log, meta_tr["meta_svr_svd_tab"].to_numpy()),
        log_mse_from_log(y_dev_log, meta_dev["meta_svr_svd_tab"].to_numpy()),
        "C=2.0, eps=0.04, 10-fold OOF vs full-train",
    )

    cb_tr_full, _ = prepare_catboost_frame(tab_tr, meta_tr)
    cb_dev_full, _ = prepare_catboost_frame(tab_dev, meta_dev)
    num_tr_full_df = prepare_numeric_frame(tab_tr, meta_tr)
    active_full_cols = [c for c in num_tr_full_df.columns if not num_tr_full_df[c].isna().all()]
    X_num_tr_full = num_tr_full_df[active_full_cols].to_numpy(dtype=np.float64)
    X_num_dev_full = prepare_numeric_frame(tab_dev, meta_dev)[active_full_cols].to_numpy(dtype=np.float64)

    # CatBoost depth and l2 sweep
    bag_kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED + 100)
    bag_splits5 = list(bag_kf5.split(tab_tr))

    cb_sweep_rows = []
    for depth in [4, 6, 8]:
        for l2 in [3.0, 6.0, 12.0]:
            oof_p = np.zeros(len(y_tr_log))
            dev_ps = []
            for fold, (tr_i, va_i) in enumerate(bag_splits5):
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
                    cb_tr_full.iloc[tr_i],
                    y_tr_log[tr_i],
                    cat_features=cat_cols,
                    eval_set=(cb_tr_full.iloc[va_i], y_tr_log[va_i]),
                    early_stopping_rounds=100,
                    verbose=False,
                )
                oof_p[va_i] = cb.predict(cb_tr_full.iloc[va_i])
                dev_ps.append(cb.predict(cb_dev_full))
            cv_m = log_mse_from_log(y_tr_log, oof_p)
            dev_m = log_mse_from_log(y_dev_log, np.mean(dev_ps, axis=0))
            print(f"    CatBoost sweep depth={depth} l2={l2:4.1f} -> CV={cv_m:.5f}, Dev={dev_m:.5f}")
            cb_sweep_rows.append(
                {"depth": depth, "l2_leaf_reg": l2, "cv_log_mse": cv_m, "dev_log_mse": dev_m}
            )
    pd.DataFrame(cb_sweep_rows).to_csv(RESULTS_DIR / "sweep_catboost.csv", index=False)

    # HistGBDT leaf count and l2 sweep
    hgb_sweep_rows = []
    for leaves in [15, 31, 63]:
        for l2 in [1.0, 5.0, 15.0]:
            oof_p = np.zeros(len(y_tr_log))
            dev_ps = []
            for fold, (tr_i, va_i) in enumerate(bag_splits5):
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
                m.fit(X_num_tr_full[tr_i], y_tr_log[tr_i])
                oof_p[va_i] = m.predict(X_num_tr_full[va_i])
                dev_ps.append(m.predict(X_num_dev_full))
            cv_m = log_mse_from_log(y_tr_log, oof_p)
            dev_m = log_mse_from_log(y_dev_log, np.mean(dev_ps, axis=0))
            print(f"    HistGBDT sweep leaves={leaves:2d} l2={l2:4.1f} -> CV={cv_m:.5f}, Dev={dev_m:.5f}")
            hgb_sweep_rows.append(
                {"max_leaf_nodes": leaves, "l2_regularization": l2, "cv_log_mse": cv_m, "dev_log_mse": dev_m}
            )
    pd.DataFrame(hgb_sweep_rows).to_csv(RESULTS_DIR / "sweep_hgb.csv", index=False)

    # 7. full stacked ensemble on train -> dev
    print("\n[7/7] Evaluating Full StackedAirbnbEnsemble (Train-only fit -> Dev)")
    cb_sweep_df = pd.DataFrame(cb_sweep_rows)
    best_cb6_l2 = float(
        cb_sweep_df[cb_sweep_df["depth"] == 6].sort_values("cv_log_mse").iloc[0]["l2_leaf_reg"]
    )
    best_cb8_l2 = float(
        cb_sweep_df[cb_sweep_df["depth"] == 8].sort_values("cv_log_mse").iloc[0]["l2_leaf_reg"]
    )
    hgb_best_row = pd.DataFrame(hgb_sweep_rows).sort_values("cv_log_mse").iloc[0]

    ens = StackedAirbnbEnsemble(
        n_oof_folds=10,
        n_bag_folds=5,
        svd_components=48,
        random_state=SEED,
        blend_l2_reg=0.005,
        cb_d6_params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": best_cb6_l2,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        },
        cb_d8_params={
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": best_cb8_l2,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        },
        cb_huber_params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": best_cb6_l2,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        },
        hgb63_params={
            "max_iter": 1000,
            "learning_rate": 0.03,
            "max_leaf_nodes": int(hgb_best_row["max_leaf_nodes"]),
            "min_samples_leaf": 25,
            "l2_regularization": float(hgb_best_row["l2_regularization"]),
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
    )
    ens.fit(X_tr_raw, txt_tr, y_tr, verbose=True)

    dev_comps = ens.predict_components_log(X_dev_raw, txt_dev)
    dev_blend_log = ens.predict_log(X_dev_raw, txt_dev)
    dev_blend_usd = np.maximum(np.exp(dev_blend_log), 1.0)

    comp_rows = []
    label_map = {
        "catboost_d6": ("Stacked CatBoost (Depth 6, RMSE)", "Stacked GBDT"),
        "catboost_d8": ("Stacked CatBoost (Depth 8, RMSE)", "Stacked GBDT"),
        "catboost_huber": ("Stacked CatBoost (Depth 6, Centered Huber)", "Stacked GBDT"),
        "hist_gbdt_63": ("Stacked HistGBDT (63 leaves)", "Stacked GBDT"),
        "hist_gbdt_31": ("Stacked HistGBDT (31 leaves)", "Stacked GBDT"),
        "extra_trees": ("Stacked ExtraTrees", "Stacked Bagging"),
        "mlp_compact": ("Stacked Compact MLP", "Stacked Neural"),
    }
    print("\nDev scores of stacked components:")
    for k, pred_dev_k in dev_comps.items():
        oof_m = log_mse_from_log(y_tr_log, ens.oof_preds_[k])
        dev_m = log_mse_from_log(y_dev_log, pred_dev_k)
        w = ens.weights_.get(k, 0.0)
        print(f"  {k:18s} | OOF={oof_m:.5f} | Dev={dev_m:.5f} | Weight={w:.4f}")
        comp_rows.append(
            {
                "component": k,
                "label": label_map[k][0],
                "oof_log_mse": oof_m,
                "dev_log_mse": dev_m,
                "blend_weight": w,
            }
        )
        record(label_map[k][0], label_map[k][1], oof_m, dev_m, f"weight={w:.3f}")

    oof_blend_log = sum(ens.weights_[k] * ens.oof_preds_[k] for k in ens.weights_)
    oof_blend_mse = log_mse_from_log(y_tr_log, oof_blend_log)
    dev_blend_mse = log_mse(y_dev, dev_blend_usd)
    record(
        "Final Stacked Ensemble (Weighted Blend)",
        "Ensemble",
        oof_blend_mse,
        dev_blend_mse,
        "OOF-optimized convex blend",
    )

    # save results
    pd.DataFrame(comparison_rows).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "ensemble_components.csv", index=False)
    ens.get_feature_importances().to_csv(RESULTS_DIR / "feature_importances.csv", index=False)

    # save best settings
    best_cfg = {
        "best_cb6_l2": best_cb6_l2,
        "best_cb8_l2": best_cb8_l2,
        "best_hgb_leaves": int(hgb_best_row["max_leaf_nodes"]),
        "best_hgb_l2": float(hgb_best_row["l2_regularization"]),
        "blend_weights": ens.weights_,
        "oof_blend_log_mse": oof_blend_mse,
        "dev_blend_log_mse": dev_blend_mse,
    }
    with open(RESULTS_DIR / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2)

    # learning curve
    print("\nComputing learning curve across training set sizes...")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_tr_log))
    lc_rows = []
    for frac in [0.15, 0.30, 0.50, 0.75, 1.0]:
        n_sub = int(round(frac * len(y_tr_log)))
        sub_idx = np.sort(perm[:n_sub])
        sub_tab = tab_tr.iloc[sub_idx].reset_index(drop=True)
        sub_t = [titles_tr[i] for i in sub_idx]
        sub_d = [descs_tr[i] for i in sub_idx]
        sub_y = y_tr_log[sub_idx]

        kf_sub = KFold(n_splits=5, shuffle=True, random_state=SEED)
        mb_sub = OOFMetaFeatureBuilder(svd_components=48, random_state=SEED, include_svr=True)
        m_sub_tr = mb_sub.fit_transform_oof(sub_tab, sub_t, sub_d, sub_y, list(kf_sub.split(sub_tab)))
        m_sub_dev = mb_sub.transform(tab_dev, titles_dev, descs_dev)

        cb_sub_tr, _ = prepare_catboost_frame(sub_tab, m_sub_tr)
        cb_sub_dev, _ = prepare_catboost_frame(tab_dev, m_sub_dev)
        # 5-fold CatBoost on this subset
        oof_sub = np.zeros(n_sub)
        dev_sub_ps = []
        for fold, (tr_i, va_i) in enumerate(kf_sub.split(cb_sub_tr)):
            cb = CatBoostRegressor(
                iterations=2500,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=best_cb6_l2,
                subsample=0.8,
                random_seed=SEED + fold,
                thread_count=-1,
                verbose=0,
            )
            cb.fit(
                cb_sub_tr.iloc[tr_i],
                sub_y[tr_i],
                cat_features=cat_cols,
                eval_set=(cb_sub_tr.iloc[va_i], sub_y[va_i]),
                early_stopping_rounds=100,
                verbose=False,
            )
            oof_sub[va_i] = cb.predict(cb_sub_tr.iloc[va_i])
            dev_sub_ps.append(cb.predict(cb_sub_dev))
        cv_m = log_mse_from_log(sub_y, oof_sub)
        dev_m = log_mse_from_log(y_dev_log, np.mean(dev_sub_ps, axis=0))
        print(f"  Learning curve frac={frac:4.2f} (n={n_sub:4d}) -> CV={cv_m:.5f}, Dev={dev_m:.5f}")
        lc_rows.append({"train_fraction": frac, "n_train": n_sub, "cv_log_mse": cv_m, "dev_log_mse": dev_m})
    pd.DataFrame(lc_rows).to_csv(RESULTS_DIR / "learning_curve.csv", index=False)

    # dev error analysis
    print("\nRunning dev error analysis...")
    residuals = y_dev_log - dev_blend_log
    sq_err = residuals ** 2
    dev_err_df = pd.DataFrame(
        {
            "row_idx": np.arange(len(y_dev)),
            "y_true_usd": y_dev,
            "y_pred_usd": dev_blend_usd,
            "y_true_log": y_dev_log,
            "y_pred_log": dev_blend_log,
            "residual_log": residuals,
            "sq_err_log": sq_err,
            "abs_err_log": np.abs(residuals),
            "minimum_nights": X_dev_raw["minimum_nights"].to_numpy(),
            "host_listings_count": X_dev_raw["host_listings_count"].to_numpy(),
            "number_of_reviews": X_dev_raw["number_of_reviews"].to_numpy(),
            "bedrooms_eff": tab_dev["txt_bedrooms_eff"].to_numpy(),
            "room_type_cat": tab_dev["txt_room_type_cat"].to_numpy(),
            "title": titles_dev,
        }
    )
    dev_err_df.to_csv(RESULTS_DIR / "dev_predictions.csv", index=False)

    # error breakdown by price, min nights, and review count
    ea_rows = []
    price_bins = pd.cut(y_dev, [0, 75, 150, 250, 400, 750, 100000])
    for grp, gdf in dev_err_df.groupby(price_bins, observed=False):
        ea_rows.append(
            {
                "slice_type": "price_tier_usd",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sq_err.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    mn_bins = pd.cut(dev_err_df["minimum_nights"].fillna(-1), [-2, 0, 2, 6, 27, 35, 1000])
    for grp, gdf in dev_err_df.groupby(mn_bins, observed=False):
        ea_rows.append(
            {
                "slice_type": "minimum_nights",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sq_err.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    rev_bins = pd.cut(dev_err_df["number_of_reviews"], [-1, 0, 5, 30, 100, 10000])
    for grp, gdf in dev_err_df.groupby(rev_bins, observed=False):
        ea_rows.append(
            {
                "slice_type": "number_of_reviews",
                "slice_value": str(grp),
                "count": len(gdf),
                "mean_log_mse": float(gdf["sq_err_log"].mean()),
                "share_of_total_mse": float(gdf["sq_err_log"].sum() / sq_err.sum()),
                "mean_bias_log": float(gdf["residual_log"].mean()),
            }
        )
    pd.DataFrame(ea_rows).to_csv(RESULTS_DIR / "error_analysis.csv", index=False)

    print("\nTop 10 largest dev residuals:")
    top_err = dev_err_df.sort_values("sq_err_log", ascending=False).head(10)
    for _, r in top_err.iterrows():
        print(
            f"  true=${r.y_true_usd:8.2f} pred=${r.y_pred_usd:7.2f} "
            f"sq_err={r.sq_err_log:5.2f} min_n={r.minimum_nights} | {r.title[:70]}"
        )

    print(f"\nAll experiments finished in {time.time() - t_start:.1f}s.")
    print(f"Final Stacked Ensemble Dev Log MSE: {dev_blend_mse:.5f} (Reference: 0.1632, Baseline: 0.4513)")

if __name__ == "__main__":
    run_experiments()
