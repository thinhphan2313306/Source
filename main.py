"""
Train 3 models (Logistic, RandomForest, XGBoost) to predict trend songs.
- Label: is_trend = (popularity >= 70)
- Genre handling:
    * main_genre normalization (rule-based)
    * mode "target"  : target encoding + smoothing (default)
    * mode "onehot"  : one-hot encode genre groups
- Optional sample weighting by genre hit-rate (with clipping) or time-decay hit-rate
- Temporal split: train < SPLIT_YEAR, test >= SPLIT_YEAR
Artifacts saved to ./artifacts/
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import Tuple, Dict, Optional

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# XGBoost is optional dependency
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


# =========================
# Config (can be overridden by CLI)
# =========================
DEFAULT_DATA = "songs_normalize.csv"
ARTIFACT_DIR = "artifacts"
SPLIT_YEAR   = 2018

GENRE_MODE   = "target"   # "target" or "onehot"
WEIGHT_MODE  = "none"     # "none", "genre_hit_rate", "time_decay"

# sample_weight clip range when WEIGHT_MODE != "none"
WEIGHT_MIN, WEIGHT_MAX = 0.5, 2.0

# target encoding smoothing
ALPHA = 50.0

# time-decay lambda (used when WEIGHT_MODE == "time_decay")
LAMBDA = 0.5  # 0.3 ~ 0.7 reasonable


AUDIO_FEATURES = [
    "danceability", "energy", "valence", "acousticness",
    "speechiness", "instrumentalness", "liveness",
    "tempo", "duration_ms"
]


# =========================
# Utils
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize_main_genre(raw_genre: str) -> str:
    """Group raw genre string to a compact main_genre."""
    if not isinstance(raw_genre, str):
        return "other"
    g = raw_genre.lower()

    if "pop" in g or "k-pop" in g:
        return "pop"
    if "hip hop" in g or "hip-hop" in g or "rap" in g or "trap" in g:
        return "hiphop_rap"
    if "r&b" in g or "rnb" in g or "soul" in g:
        return "rnb_soul"
    if "rock" in g or "metal" in g or "punk" in g:
        return "rock"
    if "indie" in g or "alternative" in g or "alt" in g:
        return "indie_alt"
    if "edm" in g or "electro" in g or "dance" in g or "house" in g or "club" in g:
        return "electronic_dance"
    if "latin" in g or "reggaeton" in g or "reggae" in g or "bachata" in g or "salsa" in g:
        return "latin"
    if "country" in g:
        return "country"
    return "other"


def temporal_split(df: pd.DataFrame, split_year: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["year"] < split_year].copy()
    test_df  = df[df["year"] >= split_year].copy()
    return train_df, test_df
def build_target_encoding(train: pd.DataFrame, alpha: float = 50.0) -> Dict[str, float]:
    """Return mapping main_genre -> smoothed P(is_trend=1 | genre)."""
    mu = train["is_trend"].mean()
    stats = train.groupby("main_genre")["is_trend"].agg(["mean", "count"])
    enc = (stats["mean"] * stats["count"] + alpha * mu) / (stats["count"] + alpha)
    mapping = enc.to_dict()
    mapping["_fallback_"] = mu
    return mapping


def compute_genre_weights(train: pd.DataFrame,
                        mode: str = "genre_hit_rate",
                        split_year: int = SPLIT_YEAR,
                        lam: float = LAMBDA) -> Dict[str, float]:
    """
    Return mapping main_genre -> weight.
    - genre_hit_rate: plain hit-rate on train
    - time_decay    : time-decay hit-rate on train (favor recent years)
    """
    if mode == "genre_hit_rate":
        hr = train.groupby("main_genre")["is_trend"].mean()
        return hr.to_dict()

    if mode == "time_decay":
        Yc = split_year
        t = train.copy()
        t["time_w"] = np.exp(-lam * (Yc - t["year"]).clip(lower=0))
        num = t.groupby("main_genre").apply(lambda s: (s["is_trend"] * s["time_w"]).sum())
        den = t.groupby("main_genre")["time_w"].sum().replace(0, np.nan)
        w = (num / den).fillna(t["is_trend"].mean())
        return w.to_dict()

    return {}  # mode "none"


def clip_scale_weights(raw_w: pd.Series,
                    wmin: float = WEIGHT_MIN,
                    wmax: float = WEIGHT_MAX) -> pd.Series:
    """Scale raw weights to [wmin, wmax] by min-max, then clip."""
    mn, mx = raw_w.min(), raw_w.max()
    if not np.isfinite(mn) or not np.isfinite(mx) or mx - mn < 1e-9:
        return pd.Series(np.ones(len(raw_w)), index=raw_w.index)
    scaled = wmin + (raw_w - mn) * (wmax - wmin) / (mx - mn)
    return scaled.clip(wmin, wmax)


    def build_features(
        train: pd.DataFrame,
        test: pd.DataFrame,
        genre_mode: str = "target",
        alpha: float = ALPHA
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Return X_train, X_test with genre handled by:
        - 'target': add numeric column 'genre_enc'
        - 'onehot': concat dummies of 'main_genre'
        """
        if genre_mode == "target":
            mapping = build_target_encoding(train, alpha=alpha)
            fallback = mapping["_fallback_"]
            train_enc = train["main_genre"].map(lambda g: mapping.get(g,fallback)).astype(float)
            test_enc  = test["main_genre"].map(lambda g: mapping.get(g, fallback)).astype(float)

            X_train = pd.concat([train[AUDIO_FEATURES], train_enc.rename("genre_enc")], axis=1)
            X_test  = pd.concat([test[AUDIO_FEATURES],  test_enc.rename("genre_enc")], axis=1)
            return X_train, X_test

        # onehot
        train_dum = pd.get_dummies(train["main_genre"], prefix="genre")
        test_dum  = pd.get_dummies(test["main_genre"],  prefix="genre")
        # align columns to avoid mismatch
        train_dum, test_dum = train_dum.align(test_dum, join="outer", axis=1, fill_value=0)
        X_train = pd.concat([train[AUDIO_FEATURES], train_dum], axis=1)
        X_test  = pd.concat([test[AUDIO_FEATURES],  test_dum],  axis=1)
        return X_train, X_test


        def evaluate_and_plot(model, name: str, X_test: pd.DataFrame, y_test: pd.Series, outdir: str):
            y_pred = model.predict(X_test)
            report = classification_report(y_test, y_pred, digits=4, output_dict=True)

            # Save text report
            with open(os.path.join(outdir, f"{name}_report.txt"), "w", encoding="utf-8") as f:
                f.write(classification_report(y_test, y_pred, digits=4))

            # Confusion Matrix
            fig, ax = plt.subplots(figsize=(4.5, 4.5))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                                    display_labels=["not_trend", "trend"],
                                                    cmap="Blues", ax=ax)
            ax.set_title(f"{name} - Confusion Matrix")
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, f"{name}_confusion_matrix.png"), dpi=160)
            plt.close(fig)

            # Feature importance if available
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                fig, ax = plt.subplots(figsize=(6, max(3, 0.25 * X_test.shape[1])))
                order = np.argsort(importances)
                ax.barh(np.array(X_test.columns)[order], np.array(importances)[order])
                ax.set_title(f"{name} - Feature Importance")
                fig.tight_layout()
                fig.savefig(os.path.join(outdir, f"{name}_feature_importance.png"), dpi=160)
                plt.close(fig)

            return report, y_pred


        def train_all_models(
            X_train: pd.DataFrame, y_train: pd.Series,
            X_test: pd.DataFrame,  y_test: pd.Series,
            sample_weight: Optional[pd.Series],
            outdir: str
        ):
            results = {}

            # 1) Logistic Regression (with scaling)
            logreg = make_pipeline(
                StandardScaler(with_mean=True, with_std=True),
                LogisticRegression(max_iter=1000)  # class_weight optional; avoid double weighting
            )
            logreg.fit(X_train, y_train, **({"logisticregression__sample_weight": sample_weight} if sample_weight is not None else {}))
            rep_lr, _ = evaluate_and_plot(logreg, "LogisticRegression", X_test, y_test, outdir)
            results["LogisticRegression"] = rep_lr

            # 2) Random Forest
            rf = RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                random_state=42,
                n_jobs=-1
            )
            rf.fit(X_train, y_train, sample_weight=sample_weight if sample_weight is not None else None)
            rep_rf, _ = evaluate_and_plot(rf, "RandomForest", X_test, y_test, outdir)
            results["RandomForest"] = rep_rf

            # 3) XGBoost
            if HAS_XGB:
                xgb = XGBClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    objective="binary:logistic",
        eval_metric="logloss",
                    n_jobs=-1
                )
                xgb.fit(X_train, y_train, sample_weight=sample_weight if sample_weight is not None else None)
                rep_xgb, _ = evaluate_and_plot(xgb, "XGBoost", X_test, y_test, outdir)
                results["XGBoost"] = rep_xgb
            else:
                print("[WARN] xgboost chưa cài; bỏ qua XGBoost. Cài bằng: pip install xgboost")

            # save json summary
            with open(os.path.join(outdir, "summary_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            return results


        def main():
            parser = argparse.ArgumentParser()
            parser.add_argument("--data", type=str, default=DEFAULT_DATA, help="Path to songs_normalize.csv")
            parser.add_argument("--split_year", type=int, default=SPLIT_YEAR)
            parser.add_argument("--genre_mode", type=str, default=GENRE_MODE, choices=["target", "onehot"])
            parser.add_argument("--weight_mode", type=str, default=WEIGHT_MODE, choices=["none", "genre_hit_rate", "time_decay"])
            parser.add_argument("--alpha", type=float, default=ALPHA, help="smoothing for target encoding")
            parser.add_argument("--lambda_decay", type=float, default=LAMBDA, help="lambda for time-decay weights")
            parser.add_argument("--outdir", type=str, default=ARTIFACT_DIR)
            args = parser.parse_args()

            ensure_dir(args.outdir)

            # 1) Load data
            df = pd.read_csv(args.data)
            for c in ["popularity", "year"]:
                if c not in df.columns:
                    raise ValueError(f"Dataset missing column '{c}'")

            # label
            df["is_trend"] = (df["popularity"] >= 70).astype(int)

            # genre normalization
            if "genre" in df.columns:
                df["main_genre"] = df["genre"].apply(normalize_main_genre)
            else:
                df["main_genre"] = "other"

            # drop rows with missing critical info
            keep_cols = AUDIO_FEATURES + ["is_trend", "year", "main_genre"]
            df = df[keep_cols].dropna()

            # 2) temporal split
            train_df, test_df = temporal_split(df, args.split_year)
            if len(train_df) == 0 or len(test_df) == 0:
                raise ValueError("Train/Test empty after temporal split. Check 'year' values and split_year.")

            y_train = train_df["is_trend"]
            y_test  = test_df["is_trend"]

            # 3) build features (genre handling)
            X_train, X_test = build_features(train_df, test_df, genre_mode=args.genre_mode, alpha=args.alpha)

            # 4) sample weights (optional)
            sample_weight = None
            if args.weight_mode != "none":
                genre_w_map = compute_genre_weights(train_df, mode=args.weight_mode,
                                                    split_year=args.split_year, lam=args.lambda_decay)
                # map to each row in train
                raw_w = train_df["main_genre"].map(genre_w_map).fillna(y_train.mean())
                sample_weight = clip_scale_weights(raw_w, WEIGHT_MIN, WEIGHT_MAX)

                # Save genre weights for reference
                pd.Series(genre_w_map, name="raw_weight").to_csv(os.path.join(args.outdir, "genre_weights_raw.csv"))
                pd.DataFrame({
        "main_genre": train_df["main_genre"].values,
                    "weight": sample_weight.values
                }).to_csv(os.path.join(args.outdir, "row_weights_train.csv"), index=False)

            # 5) Train & evaluate
            results = train_all_models(X_train, y_train, X_test, y_test, sample_weight, args.outdir)

            # 6) Save per-row predictions from best available model (prefer XGB > RF > LR)
            best_name = None
            pref = ["XGBoost", "RandomForest", "LogisticRegression"]
            for n in pref:
                if n in results:
                    best_name = n
                    break

            if best_name is not None:
                # Re-fit the chosen model to get predict_proba for export
                if best_name == "XGBoost" and HAS_XGB:
                    best = XGBClassifier(
                        n_estimators=400, learning_rate=0.05, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8, random_state=42,
                        objective="binary:logistic", eval_metric="logloss", n_jobs=-1
                    )
                elif best_name == "RandomForest":
                    best = RandomForestClassifier(
                        n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
                    )
                else:
                    best = make_pipeline(
                        StandardScaler(with_mean=True, with_std=True),
                        LogisticRegression(max_iter=1000)
                    )

                fit_kwargs = {}
                if sample_weight is not None:
                    # handle pipeline case for LR
                    if isinstance(best, type(make_pipeline(StandardScaler(), LogisticRegression()))):
                        fit_kwargs = {"logisticregression__sample_weight": sample_weight}
                    else:
                        fit_kwargs = {"sample_weight": sample_weight}

                best.fit(X_train, y_train, **fit_kwargs)

                # predict proba if available
                if hasattr(best, "predict_proba"):
                    proba = best.predict_proba(X_test)[:, 1]
                else:
                    # fallback for models without predict_proba
                    proba = best.predict(X_test).astype(float)

                out = X_test.copy()
                out["true_is_trend"] = y_test.values
                out["pred_prob_trend"] = proba
                out["pred_label"] = (proba >= 0.5).astype(int)
                out.to_csv(os.path.join(args.outdir, f"{best_name}_prediction_results.csv"), index=False)

            # 7) Dump run config
            cfg = {
                "data": args.data,
                "split_year": args.split_year,
                "genre_mode": args.genre_mode,
                "weight_mode": args.weight_mode,
                "alpha": args.alpha,
                "lambda_decay": args.lambda_decay,
                "features": AUDIO_FEATURES
            }
            with open(os.path.join(args.outdir, "run_config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)

            print("\n✅ Done. Artifacts saved at:", os.path.abspath(args.outdir))


        if __name__ == "__main__":
            main()