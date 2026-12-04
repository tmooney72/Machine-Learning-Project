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

from src.features import CamelCaseStateMixin, OOFMetaFeatureBuilder, buildTabularFeatures

catStringCols = ["host_sig_str", "nbhd_str", "rt_str"]

# smaller set of number columns used for the MLP (neural network)
compactTabCols = [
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

def prepareCatboostFrame(tabDf, metaDf=None):
    # CatBoost needs category columns stored as text
    df = tabDf.copy().reset_index(drop=True)
    df["host_sig_str"] = df["host_sig_code"].fillna(-1).astype(int).astype(str)
    df["nbhd_str"] = df["neighbourhood_id"].fillna(-1).astype(int).astype(str)
    df["rt_str"] = df["txt_room_type_cat"].fillna(-1).astype(int).astype(str)
    df = df.drop(columns=["host_sig_code"])
    if metaDf is not None:
        df = pd.concat([df, metaDf.reset_index(drop=True)], axis=1)
    return df, list(catStringCols)

def prepareNumericFrame(tabDf, metaDf=None):
    # table with only number columns for sklearn models
    df = tabDf.drop(columns=["host_sig_code"]).reset_index(drop=True)
    if metaDf is not None:
        df = pd.concat([df, metaDf.reset_index(drop=True)], axis=1)
    return df

def optimizeBlendWeights(predsDict, yTrueLog, l2Reg=0.005, maxGap=0.02):
    # find blend weights that are 0 or more and add up to 1
    mses = {
        k: float(np.mean((yTrueLog - np.maximum(p, 0.0)) ** 2))
        for k, p in predsDict.items()
    }
    bestMse = min(mses.values())
    eligible = [k for k, m in mses.items() if m <= bestMse + maxGap]
    if not eligible:
        eligible = list(predsDict.keys())

    P = np.column_stack([predsDict[k] for k in eligible])
    k = len(eligible)
    w0 = np.full(k, 1.0 / k)

    def loss(w):
        pred = P @ w
        mse = float(np.mean((yTrueLog - pred) ** 2))
        shrink = l2Reg * float(np.sum((w - 1.0 / k) ** 2))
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

    out = {name: 0.0 for name in predsDict}
    for name, val in zip(eligible, w):
        out[name] = float(val)
    return out

class CenteredCatBoostHuber(CamelCaseStateMixin):
    # CatBoost Huber starts its guesses at 0, so subtract the average first and add it back when predicting

    def __init__(self, **cbParams):
        self.cbParams = cbParams
        self.mean_ = 0.0
        self.model_ = None

    def fit(self, xTr, yTr, cat_features, eval_set=None, early_stopping_rounds=120):
        self.mean_ = float(np.mean(yTr))
        self.model_ = CatBoostRegressor(**self.cbParams)
        es = (eval_set[0], eval_set[1] - self.mean_) if eval_set is not None else None
        self.model_.fit(
            xTr,
            yTr - self.mean_,
            cat_features=cat_features,
            eval_set=es,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False,
        )
        return self

    def predict(self, X):
        assert self.model_ is not None
        return self.model_.predict(X) + self.mean_

class StackedAirbnbEnsemble(CamelCaseStateMixin):
    # two-layer combined model (first-layer text/neighbour helper predictions + 7 averaged second-layer models)

    def __init__(
        self,
        nOofFolds=10,
        nBagFolds=5,
        svdComponents=48,
        randomState=471,
        blendL2Reg=0.005,
        cbD6Params=None,
        cbD8Params=None,
        cbHuberParams=None,
        hgb63Params=None,
        hgb31Params=None,
        etParams=None,
        mlpParams=None,
        fixedWeights=None,
    ):
        self.nOofFolds = nOofFolds
        self.nBagFolds = nBagFolds
        self.svdComponents = svdComponents
        self.randomState = randomState
        self.blendL2Reg = blendL2Reg
        self.fixedWeights = fixedWeights

        self.cbD6Params = cbD6Params or {
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "RMSE",
        }
        self.cbD8Params = cbD8Params or {
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.5,
            "loss_function": "RMSE",
        }
        self.cbHuberParams = cbHuberParams or {
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "subsample": 0.8,
            "random_strength": 1.0,
            "loss_function": "Huber:delta=1.0",
        }
        self.hgb63Params = hgb63Params or {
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
        self.hgb31Params = hgb31Params or {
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
        self.etParams = etParams or {
            "n_estimators": 200,
            "max_depth": 18,
            "max_features": 0.45,
            "min_samples_leaf": 5,
            "n_jobs": -1,
        }
        self.mlpParams = mlpParams or {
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

    def selectCompactCols(self, numDf):
        metaCols = [c for c in numDf.columns if c.startswith("meta_")]
        tabCols = [c for c in compactTabCols if c in numDf.columns]
        cols = metaCols + tabCols
        return [c for c in cols if not numDf[c].isna().all()]

    def fit(self, xRaw, rawTexts, yUsd, verbose=True):
        yLog = np.log(np.asarray(yUsd, dtype=np.float64))
        tabDf, titles, descs = buildTabularFeatures(xRaw, rawTexts)

        # first-layer helper predictions (each row is predicted by a model that never saw that row)
        oofKf = KFold(
            n_splits=self.nOofFolds, shuffle=True, random_state=self.randomState
        )
        oofSplits = list(oofKf.split(tabDf))
        self.metaBuilder_ = OOFMetaFeatureBuilder(
            svdComponents=self.svdComponents,
            randomState=self.randomState,
            includeSvr=True,
        )
        metaOof = self.metaBuilder_.fitTransformOof(
            tabDf, titles, descs, yLog, oofSplits
        )

        # build the input tables for the second-layer models
        cbDf, self.catCols_ = prepareCatboostFrame(tabDf, metaOof)
        numDf = prepareNumericFrame(tabDf, metaOof)
        self.activeNumCols_ = [c for c in numDf.columns if not numDf[c].isna().all()]
        self.compactCols_ = self.selectCompactCols(numDf)
        self.cbCols_ = list(cbDf.columns)

        xNum = numDf[self.activeNumCols_].to_numpy(dtype=np.float64)
        xCompact = numDf[self.compactCols_].to_numpy(dtype=np.float64)

        bagKf = KFold(
            n_splits=self.nBagFolds,
            shuffle=True,
            random_state=self.randomState + 100,
        )
        bagSplits = list(bagKf.split(tabDf))

        self.models_ = {
            "catboost_d6": [],
            "catboost_d8": [],
            "catboost_huber": [],
            "hist_gbdt_63": [],
            "hist_gbdt_31": [],
            "extra_trees": [],
            "mlp_compact": [],
        }
        oofPreds = {
            k: np.zeros(len(tabDf), dtype=np.float64) for k in self.models_
        }

        for fold, (trI, vaI) in enumerate(bagSplits):
            seed = self.randomState + fold * 17

            # 1. CatBoost depth 6
            cb6 = CatBoostRegressor(
                **self.cbD6Params,
                random_seed=seed,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cb6.fit(
                cbDf.iloc[trI],
                yLog[trI],
                cat_features=self.catCols_,
                eval_set=(cbDf.iloc[vaI], yLog[vaI]),
                early_stopping_rounds=120,
                verbose=False,
            )
            oofPreds["catboost_d6"][vaI] = cb6.predict(cbDf.iloc[vaI])
            self.models_["catboost_d6"].append(cb6)

            # 2. CatBoost depth 8
            cb8 = CatBoostRegressor(
                **self.cbD8Params,
                random_seed=seed + 1,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cb8.fit(
                cbDf.iloc[trI],
                yLog[trI],
                cat_features=self.catCols_,
                eval_set=(cbDf.iloc[vaI], yLog[vaI]),
                early_stopping_rounds=120,
                verbose=False,
            )
            oofPreds["catboost_d8"][vaI] = cb8.predict(cbDf.iloc[vaI])
            self.models_["catboost_d8"].append(cb8)

            # 3. CatBoost depth 6 (Huber)
            cbh = CenteredCatBoostHuber(
                **self.cbHuberParams,
                random_seed=seed + 2,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
            cbh.fit(
                cbDf.iloc[trI],
                yLog[trI],
                cat_features=self.catCols_,
                eval_set=(cbDf.iloc[vaI], yLog[vaI]),
                early_stopping_rounds=120,
            )
            oofPreds["catboost_huber"][vaI] = cbh.predict(cbDf.iloc[vaI])
            self.models_["catboost_huber"].append(cbh)

            # 4. HistGBDT (63 leaves per tree)
            h63 = HistGradientBoostingRegressor(
                **self.hgb63Params,
                random_state=seed + 3,
            )
            h63.fit(xNum[trI], yLog[trI])
            oofPreds["hist_gbdt_63"][vaI] = h63.predict(xNum[vaI])
            self.models_["hist_gbdt_63"].append(h63)

            # 5. HistGBDT (31 leaves per tree)
            h31 = HistGradientBoostingRegressor(
                **self.hgb31Params,
                random_state=seed + 4,
            )
            h31.fit(xNum[trI], yLog[trI])
            oofPreds["hist_gbdt_31"][vaI] = h31.predict(xNum[vaI])
            self.models_["hist_gbdt_31"].append(h31)

            # 6. ExtraTrees
            etPipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("et", ExtraTreesRegressor(**self.etParams, random_state=seed + 5)),
                ]
            )
            etPipe.fit(xNum[trI], yLog[trI])
            oofPreds["extra_trees"][vaI] = etPipe.predict(xNum[vaI])
            self.models_["extra_trees"].append(etPipe)

            # 7. MLP (neural network)
            nQ = min(500, max(50, len(trI) // 4))
            mlpPipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "qt",
                        QuantileTransformer(
                            n_quantiles=nQ,
                            output_distribution="normal",
                            random_state=seed + 6,
                        ),
                    ),
                    ("sc", StandardScaler()),
                    ("mlp", MLPRegressor(**self.mlpParams, random_state=seed + 6)),
                ]
            )
            mlpPipe.fit(xCompact[trI], yLog[trI])
            oofPreds["mlp_compact"][vaI] = mlpPipe.predict(xCompact[vaI])
            self.models_["mlp_compact"].append(mlpPipe)

        self.oofPreds_ = oofPreds
        if self.fixedWeights is not None:
            self.weights_ = dict(self.fixedWeights)
        else:
            self.weights_ = optimizeBlendWeights(
                oofPreds, yLog, l2Reg=self.blendL2Reg, maxGap=0.02
            )

        if verbose:
            for k, p in oofPreds.items():
                mse = float(np.mean((yLog - np.maximum(p, 0.0)) ** 2))
                w = self.weights_.get(k, 0.0)
                print(f"  [OOF] {k:20s} log_mse={mse:.5f}  weight={w:.4f}")
            blendOof = sum(self.weights_[k] * oofPreds[k] for k in self.weights_)
            bMse = float(np.mean((yLog - np.maximum(blendOof, 0.0)) ** 2))
            print(f"  [OOF] {'ENSEMBLE BLEND':20s} log_mse={bMse:.5f}")

        return self

    def predictComponentsLog(self, xRaw, rawTexts):
        tabDf, titles, descs = buildTabularFeatures(xRaw, rawTexts)
        metaDf = self.metaBuilder_.transform(tabDf, titles, descs)

        cbDf, _ = prepareCatboostFrame(tabDf, metaDf)
        cbDf = cbDf[self.cbCols_]
        numDf = prepareNumericFrame(tabDf, metaDf)
        xNum = numDf[self.activeNumCols_].to_numpy(dtype=np.float64)
        xCompact = numDf[self.compactCols_].to_numpy(dtype=np.float64)

        out = {}
        for name in ["catboost_d6", "catboost_d8", "catboost_huber"]:
            preds = [m.predict(cbDf) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        for name in ["hist_gbdt_63", "hist_gbdt_31", "extra_trees"]:
            preds = [m.predict(xNum) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        for name in ["mlp_compact"]:
            preds = [m.predict(xCompact) for m in self.models_[name]]
            out[name] = np.mean(preds, axis=0)
        return out

    def predictLog(self, xRaw, rawTexts):
        comps = self.predictComponentsLog(xRaw, rawTexts)
        predLog = sum(self.weights_[k] * comps[k] for k in self.weights_)
        return np.maximum(predLog, 0.0)

    def predict(self, xRaw, rawTexts):
        return np.maximum(np.exp(self.predictLog(xRaw, rawTexts)), 1.0)

    def getFeatureImportances(self):
        imps = np.mean(
            [m.get_feature_importance() for m in self.models_["catboost_d6"]], axis=0
        )
        return (
            pd.DataFrame({"feature": self.cbCols_, "importance": imps})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
