"""Freight Rate Prediction Challenge - end-to-end pipeline.

Steps
  1. Load + clean data (weight sign errors, missing values, corrupted targets).
  2. Time-based (forward-chaining) validation on data/train_test.csv.
  3. Fit the final LightGBM model on all cleaned development data.
  4. Predict data/validation.csv -> validation_predictions.csv
  5. Predict data/december_chart_inputs.csv (fixed lane, date-only changes).

Usage:  python train_predict.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("outputs")
EQUIP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
SEEDS = (0, 1, 2)
OUTLIER_LOG_THRESHOLD = 0.5   # |log(actual/expected)| > 0.5  (~ +-65%) => corrupted label
PARAMS = dict(
    objective="regression", learning_rate=0.03, n_estimators=1000, num_leaves=63,
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
)
# Forward-chaining folds: (name, train end (exclusive), test start, test end (exclusive))
FOLDS = [
    ("Jul-Aug", "2025-07-01", "2025-07-01", "2025-09-01"),
    ("Aug-Sep", "2025-08-01", "2025-08-01", "2025-10-01"),
    ("Sep-Oct", "2025-09-01", "2025-09-01", "2025-11-01"),
    ("Oct",     "2025-10-01", "2025-10-01", "2025-11-01"),
]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame, day_mi: pd.Series | None = None) -> pd.DataFrame:
    """Feature matrix. No raw date / month / trend features: the test period (Nov-Dec)
    lies outside the training period, so tree models could not extrapolate them."""
    f = pd.DataFrame(index=df.index)
    f["log_dist"] = np.log(df["distance"])
    f["hav"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    f["road_ratio"] = df["distance"] / f["hav"]
    w = df["weight"].abs()                       # 292+145 rows have a flipped sign
    f["weight"] = w                              # NaN kept (LightGBM handles it) + flag
    f["w_missing"] = w.isna().astype(int)
    f["w_cap"] = (w >= 47_500).astype(int)       # weights are clipped at 47,500
    f["equip"] = df["equipment"].map(EQUIP)
    for c in ("pickup", "delivery"):
        f[f"{c}_lat"], f[f"{c}_lon"] = df[f"{c}_lat"], df[f"{c}_lon"]
    day = day_mi if day_mi is not None else df.groupby("date")["market_index"].transform("mean")
    f["mi_day"] = day                            # daily market level
    f["mi"] = df["market_index"].fillna(day)     # missing per-load index -> daily level
    f["mi_dev"] = f["mi"] - f["mi_day"]
    f["qs"] = df["quote_signal"]
    return f


def flag_corrupted_labels(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Robust (Huber) first-pass model; rows whose log-residual is huge are bad labels."""
    m = lgb.LGBMRegressor(**{**PARAMS, "objective": "huber", "alpha": 0.3, "n_estimators": 300,
                             "learning_rate": 0.05, "num_leaves": 31, "random_state": 0}).fit(X, y)
    return (np.abs(y - m.predict(X)) > OUTLIER_LOG_THRESHOLD).to_numpy()


def fit_ensemble(X: pd.DataFrame, y: pd.Series):
    return [lgb.LGBMRegressor(**PARAMS, random_state=s).fit(X, y) for s in SEEDS]


def predict_rate(models, X: pd.DataFrame) -> np.ndarray:
    return np.exp(np.mean([m.predict(X) for m in models], axis=0))


def metrics(actual, pred) -> dict:
    ape = np.abs(actual - pred) / actual
    return dict(MAE=np.mean(np.abs(actual - pred)), RMSE=np.sqrt(np.mean((actual - pred) ** 2)),
                MAPE_pct=ape.mean() * 100, MdAPE_pct=np.median(ape) * 100)


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Naive benchmark: median rate-per-mile by distance band x equipment."""
    bins = [0, 150, 300, 600, 1000, 1500, 2500, 4000]
    t = train.assign(band=pd.cut(train.distance, bins), rpm=train.posted_rate / train.distance)
    med = t.groupby(["band", "equipment"], observed=True).rpm.median()
    s = test.assign(band=pd.cut(test.distance, bins))
    return np.array([med[(b, e)] for b, e in zip(s.band, s.equipment)]) * test.distance.to_numpy()


def cross_validate(train: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for name, tr_end, te_start, te_end in FOLDS:
        a = train.date < tr_end
        b = (train.date >= te_start) & (train.date < te_end)
        bad_a = flag_corrupted_labels(X[a], y[a])
        bad_b = flag_corrupted_labels(X[b], y[b])      # only used to report a "clean labels" score
        models = fit_ensemble(X[a][~bad_a], y[a][~bad_a])
        pred = predict_rate(models, X[b])
        base = baseline_predict(train[a][~bad_a], train[b])
        actual = np.exp(y[b]).to_numpy()
        for label, p in (("Baseline (median rate/mile)", base), ("LightGBM (final model)", pred)):
            for scope, mask in (("all labels", np.ones(len(actual), bool)), ("clean labels", ~bad_b)):
                rows.append({"fold": name, "model": label, "scope": scope, "n": int(mask.sum()),
                             **metrics(actual[mask], p[mask])})
    return pd.DataFrame(rows)


def december_features(dec: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """The December file only has pickup/delivery/distance/equipment/weight/date, so the other
    model inputs are filled from validation.csv (features only - never labels):
      * lat/lon  : city coordinates looked up from the development data
      * market_index : that date's mean market_index in validation.csv
      * quote_signal : that date's median quote_signal in validation.csv (per-load noise unknown)
    """
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    d = dec.copy()
    d["date"] = pd.to_datetime(d["date"])
    for c in ("pickup", "delivery"):
        d[f"{c}_lat"] = d[c].map(coords["lat"])
        d[f"{c}_lon"] = d[c].map(coords["lon"])
    if d[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise SystemExit("December cities missing from coordinate lookup")
    v = val.assign(date=pd.to_datetime(val["date"]))
    d["market_index"] = d["date"].map(v.groupby("date")["market_index"].mean())
    d["quote_signal"] = d["date"].map(v.groupby("date")["quote_signal"].median())
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true", help="skip forward-chaining validation")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")

    X, y = build_features(train), np.log(train["posted_rate"])

    if not args.skip_cv:
        cv = cross_validate(train, X, y)
        cv.to_csv(OUT / "cv_results.csv", index=False)
        summary = cv.groupby(["model", "scope"])[["MAE", "RMSE", "MAPE_pct", "MdAPE_pct"]].mean().round(2)
        summary.to_csv(OUT / "cv_summary.csv")
        print("Forward-chaining CV (mean over folds):\n", summary, "\n")

    bad = flag_corrupted_labels(X, y)
    print(f"Dropped {bad.sum()} corrupted training labels ({bad.mean():.2%}); fitting on {(~bad).sum()} rows")
    models = fit_ensemble(X[~bad], y[~bad])
    imp = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in models], axis=0), index=X.columns)
    (imp / imp.sum()).sort_values(ascending=False).round(4).to_csv(OUT / "feature_importance.csv", header=["gain_share"])

    # ---- final validation predictions (same row order / ids as the template)
    Xv = build_features(val)
    pred = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": predict_rate(models, Xv).round(2)})
    pred = template[["load_id"]].merge(pred, on="load_id", how="left")
    assert pred["predicted_rate"].notna().all() and len(pred) == 12_000
    pred.to_csv("validation_predictions.csv", index=False)
    print("Wrote validation_predictions.csv", pred.shape)

    # ---- fixed December chart inputs
    d = december_features(dec, train, val)
    Xd = build_features(d, day_mi=d["market_index"])
    dec_out = dec.copy()
    dec_out["predicted_rate"] = predict_rate(models, Xd).round(2)
    dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("Filled data/december_chart_inputs.csv", dec_out.shape)


if __name__ == "__main__":
    main()
