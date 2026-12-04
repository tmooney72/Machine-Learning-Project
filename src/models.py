"""Stacked ensemble and model helpers for Task 12."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from src.features import OOFMetaFeatureBuilder, build_tabular_features

CAT_COLS = ["host_sig_str", "nbhd_str", "rt_str"]

# smaller set of numeric columns used for the MLP
COMPACT_TAB_COLS = [
    "latitude",
    "longitude",
    "minimum_nights",
    "log_minimum_nights",
    "min_nights_ge7",
    "min_nights_ge28",
    "min_nights_ge30",
    "min_to_max_nights_ratio",
    "availability_30",
    "availability_90",
    "availability_365",
    "avail_pressure_30_90",
    "log_number_of_reviews",
    "log_number_of_reviews_ltm",
    "log_reviews_per_month",
    "log_days_first_review",
    "log_days_last_review",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
    "review_scores_value",
    "score_rating_minus_value",
    "score_clean_minus_value",
    "log_host_listings_count",
    "log_calc_host_listings_count",
    "host_local_ratio",
    "host_is_superhost",
    "dist_pike_place_km",
    "dist_uw_km",
    "dist_min_landmark_km",
    "txt_bedrooms_eff",
    "txt_log_bedrooms_eff",
    "txt_baths_best",
    "txt_log_guests",
    "txt_log_sqft",
    "txt_units_full",
    "txt_room_type_cat",
    "txt_luxury_amen_cnt",
    "txt_budget_cue_cnt",
    "ix_br_x_shortterm",
    "ix_br_div_dist_dt",
    "ix_lux_x_shortterm",
    "ix_longterm_room",
    "ix_shortterm_house",
    "kw_private_room",
    "kw_shared_space",
    "kw_studio",
    "kw_hotel",
    "kw_luxury",
    "kw_hottub",
    "kw_view",
    "kw_waterfront",
    "kw_ac",
]

def prepare_catboost_frame(tab_df, meta_df=None):
    # CatBoost needs categorical columns as strings
    df = tab_df.copy().reset_index(drop=True)
    df["host_sig_str"] = df["host_sig_code"].fillna(-1).astype(int).astype(str)
    df["nbhd_str"] = df["neighbourhood_id"].fillna(-1).astype(int).astype(str)
    df["rt_str"] = df["txt_room_type_cat"].fillna(-1).astype(int).astype(str)
    df = df.drop(columns=["host_sig_code"])
    if meta_df is not None:
        df = pd.concat([df, meta_df.reset_index(drop=True)], axis=1)
    return df, list(CAT_COLS)

def prepare_numeric_frame(tab_df, meta_df=None):
    # numeric-only table for sklearn models
    df = tab_df.drop(columns=["host_sig_code"]).reset_index(drop=True)
    if meta_df is not None:
        df = pd.concat([df, meta_df.reset_index(drop=True)], axis=1)
    return df

def optimize_blend_weights(preds_dict, y_true_log, l2_reg=0.005, max_gap=0.02):
    # find non-negative blend weights that sum to 1
    mses = {
        k: float(np.mean((y_true_log - np.maximum(p, 0.0)) ** 2))
        for k, p in preds_dict.items()
    }
    best_mse = min(mses.values())
    eligible = [k for k, m in mses.items() if m <= best_mse + max_gap]
    if not eligible:
        eligible = list(preds_dict.keys())

    P = np.column_stack([preds_dict[k] for k in eligible])
    k = len(eligible)
    w0 = np.full(k, 1.0 / k)

    def loss(w):
        pred = P @ w
        mse = float(np.mean((y_true_log - pred) ** 2))
        shrink = l2_reg * float(np.sum((w - 1.0 / k) ** 2))
        return mse + shrink

    res = minimize(
        loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)

    out = {name: 0.0 for name in preds_dict}
    for name, val in zip(eligible, w):
        out[name] = float(val)
    return out

class CenteredCatBoostHuber:
    # CatBoost Huber starts at 0, so subtract the mean first and add it back on predict

    def __init__(self, **cb_params):
        self.cb_params = cb_params
        self.mean_ = 0.0
        self.model_ = None

    def fit(self, X_tr, y_tr, cat_features, eval_set=None, early_stopping_rounds=120):
        self.mean_ = float(np.mean(y_tr))
        self.model_ = CatBoostRegressor(**self.cb_params)
        es = (eval_set[0], eval_set[1] - self.mean_) if eval_set is not None else None
        self.model_.fit(
            X_tr,
            y_tr - self.mean_,
            cat_features=cat_features,
            eval_set=es,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False,
        )
        return self

    def predict(self, X):
        assert self.model_ is not None
        return self.model_.predict(X) + self.mean_

class StackedAirbnbEnsemble:
    # two-level stacked ensemble (level-1 text/kNN features + 7 bagged level-2 models)

    def __init__(
        self,
        n_oof_folds=10,
        n_bag_folds=5,
        svd_components=48,
        random_state=471,
        blend_l2_reg=0.005,
        cb_d6_params=None,
        cb_d8_params=None,
        cb_huber_params=None,
        hgb63_params=None,
        hgb31_params=None,
        et_params=None,
        mlp_params=None,
        fixed_weights=None,
    ):
        self.n_oof_folds = n_oof_folds
        self.n_bag_folds = n_bag_folds
        self.svd_components = svd_components
        self.random_state = random_state
        self.blend_l2_reg = blend_l2_reg
        self.fixed_weights = fixed_weights

        self.cb_d6_params = cb_d6_params or {
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        }
        self.cb_d8_params = cb_d8_params or {
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        }
        self.cb_huber_params = cb_huber_params or {
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        }
        self.hgb63_params = hgb63_params or {
            "max_iter": 1000,
            "learning_rate": 0.03,
            "max_leaf_nodes": 63,
            "min_samples_leaf": 25,
            "l2_regularization": 5.0,
            "max_features": 0.6,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 40,
        }
        self.hgb31_params = hgb31_params or {
            "max_iter": 1000,
            "learning_rate": 0.025,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 2.0,
            "max_features": 0.45,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 40,
        }
        self.et_params = et_params or {
            "n_estimators": 200,
            "max_depth": 18,
            "max_features": 0.45,
            "min_samples_leaf": 5,
            "n_jobs": -1,
        }
        self.mlp_params = mlp_params or {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "alpha": 2.0,
            "learning_rate_init": 1e-3,
            "max_iter": 400,
            "early_stopping": True,
            "validation_fraction": 0.12,
            "n_iter_no_change": 25,
            "batch_size": 128,
        }

    def _select_compact_cols(self, num_df):
        meta_cols = [c for c in num_df.columns if c.startswith("meta_")]
        tab_cols = [c for c in COMPACT_TAB_COLS if c in num_df.columns]
        cols = meta_cols + tab_cols
        return [c for c in cols if not num_df[c].isna().all()]

    def fit(self, X_raw, raw_texts, y_usd, verbose=True):
        y_log = np.log(np.asarray(y_usd, dtype=np.float64))
        tab_df, titles, descs = build_tabular_features(X_raw, raw_texts)

        # level-1 out-of-fold features
        oof_kf = KFold(
            n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state
        )
        oof_splits = list(oof_kf.split(tab_df))
        self.meta_builder_ = OOFMetaFeatureBuilder(
            svd_components=self.svd_components,
            random_state=self.random_state,
            include_svr=True,
        )
        meta_oof = self.meta_builder_.fit_transform_oof(
            tab_df, titles, descs, y_log, oof_splits
        )

        # build feature tables for level-2 models
        cb_df, self.cat_cols_ = prepare_catboost_frame(tab_df, meta_oof)
        num_df = prepare_numeric_frame(tab_df, meta_oof)
        self.active_num_cols_ = [c for c in num_df.columns if not num_df[c].isna().all()]
        self.compact_cols_ = self._select_compact_cols(num_df)
        self.cb_cols_ = list(cb_df.columns)

        X_num = num_df[self.active_num_cols_].to_numpy(dtype=np.float64)
        X_compact = num_df[self.compact_cols_].to_numpy(dtype=np.float64)

        bag_kf = KFold(
            n_splits=self.n_bag_folds,
            shuffle=True,
            random_state=self.random_state + 100,
        )
        bag_splits = list(bag_kf.split(tab_df))

        self.models_ = {
            "catboost_d6": [],
            "catboost_d8": [],
            "catboost_huber": [],
            "hist_gbdt_63": [],
            "hist_gbdt_31": [],
            "extra_trees": [],
            "mlp_compact": [],
        }
        oof_preds = {
            k: np.zeros(len(tab_df), dtype=np.float64) for k in self.models_
        }

        for fold, (tr_i, va_i) in enumerate(bag_splits):
            seed = self.random_state + fold * 17

            # 1. CatBoost depth 6
            cb6 = CatBoostRegressor(
                **self.cb_d6_params,
                random_seed=seed,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cb6.fit(
                cb_df.iloc[tr_i],
                y_log[tr_i],
                cat_features=self.cat_cols_,
                eval_set=(cb_df.iloc[va_i], y_log[va_i]),
                early_stopping_rounds=120,
                verbose=False,
            )
            oof_preds["catboost_d6"][va_i] = cb6.predict(cb_df.iloc[va_i])
            self.models_["catboost_d6"].append(cb6)

            # 2. CatBoost depth 8
            cb8 = CatBoostRegressor(
                **self.cb_d8_params,
                random_seed=seed + 1,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cb8.fit(
                cb_df.iloc[tr_i],
                y_log[tr_i],
                cat_features=self.cat_cols_,
                eval_set=(cb_df.iloc[va_i], y_log[va_i]),
                early_stopping_rounds=120,
                verbose=False,
            )
            oof_preds["catboost_d8"][va_i] = cb8.predict(cb_df.iloc[va_i])
            self.models_["catboost_d8"].append(cb8)

            # 3. CatBoost depth 6 (Huber)
            cbh = CenteredCatBoostHuber(
                **self.cb_huber_params,
                random_seed=seed + 2,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cbh.fit(
                cb_df.iloc[tr_i],
                y_log[tr_i],
                cat_features=self.cat_cols_,
                eval_set=(cb_df.iloc[va_i], y_log[va_i]),
                early_stopping_rounds=120,
            )
            oof_preds["catboost_huber"][va_i] = cbh.predict(cb_df.iloc[va_i])
            self.models_["catboost_huber"].append(cbh)

            # 4. HistGBDT (63 leaves)
            h63 = HistGradientBoostingRegressor(
                **self.hgb63_params,
                random_state=seed + 3,
            )
            h63.fit(X_num[tr_i], y_log[tr_i])
            oof_preds["hist_gbdt_63"][va_i] = h63.predict(X_num[va_i])
            self.models_["hist_gbdt_63"].append(h63)

            # 5. HistGBDT (31 leaves)
            h31 = HistGradientBoostingRegressor(
                **self.hgb31_params,
                random_state=seed + 4,
            )
            h31.fit(X_num[tr_i], y_log[tr_i])
            oof_preds["hist_gbdt_31"][va_i] = h31.predict(X_num[va_i])
            self.models_["hist_gbdt_31"].append(h31)

            # 6. ExtraTrees
            et_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("et", ExtraTreesRegressor(**self.et_params, random_state=seed + 5)),
                ]
            )
            et_pipe.fit(X_num[tr_i], y_log[tr_i])
            oof_preds["extra_trees"][va_i] = et_pipe.predict(X_num[va_i])
            self.models_["extra_trees"].append(et_pipe)

            # 7. MLP
            n_q = min(500, max(50, len(tr_i) // 4))
            mlp_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "qt",
                        QuantileTransformer(
                            n_quantiles=n_q,
                            output_distribution="normal",
                            random_state=seed + 6,
                        ),
                    ),
                    ("sc", StandardScaler()),
                    ("mlp", MLPRegressor(**self.mlp_params, random_state=seed + 6)),
                ]
            )
            mlp_pipe.fit(X_compact[tr_i], y_log[tr_i])
            oof_preds["mlp_compact"][va_i] = mlp_pipe.predict(X_compact[va_i])
            self.models_["mlp_compact"].append(mlp_pipe)

        self.oof_preds_ = oof_preds
        if self.fixed_weights is not None:
            self.weights_ = dict(self.fixed_weights)
        else:
            self.weights_ = optimize_blend_weights(
                oof_preds, y_log, l2_reg=self.blend_l2_reg, max_gap=0.02
            )

        if verbose:
            for k, p in oof_preds.items():
                mse = float(np.mean((y_log - np.maximum(p, 0.0)) ** 2))
                w = self.weights_.get(k, 0.0)
                print(f"  [OOF] {k:20s} log_mse={mse:.5f}  weight={w:.4f}")
            blend_oof = sum(self.weights_[k] * oof_preds[k] for k in self.weights_)
            b_mse = float(np.mean((y_log - np.maximum(blend_oof, 0.0)) ** 2))
            print(f"  [OOF] {'ENSEMBLE BLEND':20s} log_mse={b_mse:.5f}")

        return self

    def predict_components_log(self, X_raw, raw_texts):
        tab_df, titles, descs = build_tabular_features(X_raw, raw_texts)
        meta_df = self.meta_builder_.transform(tab_df, titles, descs)

        cb_df, _ = prepare_catboost_frame(tab_df, meta_df)
        cb_df = cb_df[self.cb_cols_]
        num_df = prepare_numeric_frame(tab_df, meta_df)
        X_num = num_df[self.active_num_cols_].to_numpy(dtype=np.float64)
        X_compact = num_df[self.compact_cols_].to_numpy(dtype=np.float64)

        out = {}
        for name in ["catboost_d6", "catboost_d8", "catboost_huber"]:
            preds = [m.predict(cb_df) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        for name in ["hist_gbdt_63", "hist_gbdt_31", "extra_trees"]:
            preds = [m.predict(X_num) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        for name in ["mlp_compact"]:
            preds = [m.predict(X_compact) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        return out

    def predict_log(self, X_raw, raw_texts):
        comps = self.predict_components_log(X_raw, raw_texts)
        pred_log = sum(self.weights_[k] * comps[k] for k in self.weights_)
        return np.maximum(pred_log, 0.0)

    def predict(self, X_raw, raw_texts):
        return np.maximum(np.exp(self.predict_log(X_raw, raw_texts)), 1.0)

    def get_feature_importances(self):
        imps = np.mean(
            [m.get_feature_importance() for m in self.models_["catboost_d6"]], axis=0
        )
        return (
            pd.DataFrame({"feature": self.cb_cols_, "importance": imps})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
