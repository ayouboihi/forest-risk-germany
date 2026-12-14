"""Step 7: XGBoost forecasts of next-year forest loss, baselines, ablations and SHAP.

Protocols
  fixed    train on target years 2004-2018, forecast 2019-2025 (the model never saw the drought wave)
  rolling  for every year Y in 2019-2025 train on 2004..Y-1 and forecast Y (how an early-warning system
           would run operationally); the same model trained on 2004-2025 forecasts 2026
Baselines: persistence (last year's loss in the cell), neighbourhood persistence (3.5 km), climatology.
Ablations (rolling): without climate, without MODIS, without GRACE, loss history only, + oracle weather of Y.
Outputs: outputs/scores.csv, outputs/preds/*.npy, outputs/shap_*.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config as C
from src.data import group, load, names, stack
from src.evaluate import scores

TEST = list(range(2019, 2026))
PRED = C.OUT / "preds"
# Strongly regularised trees with a fixed number of rounds: early stopping on a single held-out year was
# unstable (it stopped after 3-150 rounds depending on the year), because years differ much more than cells.
PARAMS = dict(objective="binary:logistic", tree_method="hist", max_depth=6, learning_rate=0.03,
              subsample=0.8, colsample_bytree=0.5, min_child_weight=200, reg_lambda=10, nthread=8)
ROUNDS = 500
HALF_LIFE = 4      # years; recent years weigh more, so the model can follow the post-2018 bark-beetle regime


def fit(train_years, cols, seed=0):
    X, y, w, yr = stack(train_years, cols, sample_rate=0.2, seed=seed)
    w = w * 0.5 ** ((train_years[-1] - yr) / HALF_LIFE)
    return xgb.train(PARAMS | {"seed": seed}, xgb.DMatrix(X, y, weight=w), ROUNDS)


def predict(model, Y, cols):
    d = load(Y)
    p = model.predict(xgb.DMatrix(d["X"][:, cols].astype(np.float32)))
    return p, d


def record(rows, protocol, model, Y, pred, d):
    ok = d["ok"]
    rows.append({"protocol": protocol, "model": model, "year": Y, **scores(pred[ok], d["y"][ok], d["R"][ok])})
    print(protocol, model, Y, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)


def main():
    PRED.mkdir(parents=True, exist_ok=True)
    feat = names()
    fidx = {n: i for i, n in enumerate(feat)}
    groups = {n: group(n) for n in feat}
    base = [i for n, i in fidx.items() if groups[n] != "oracle_weather"]
    variants = {
        "xgb": base,
        "xgb_no_climate": [i for i in base if groups[feat[i]] != "climate"],
        "xgb_no_modis": [i for i in base if groups[feat[i]] != "modis"],
        "xgb_no_grace": [i for i in base if groups[feat[i]] != "grace"],
        "xgb_history_only": [i for i in base if groups[feat[i]] == "loss_history"],
        "xgb_oracle_weather": list(fidx.values()),
    }
    rows = []

    # baselines
    clim_sum = {}
    for Y in TEST:
        d = load(Y)
        X = d["X"].astype(np.float32)
        train = [load(t) for t in range(C.FIRST_TARGET, Y)]
        clim = np.nanmean(np.stack([np.where(t["ok"], t["y"], np.nan) for t in train]), 0)
        clim = np.nan_to_num(clim, nan=np.nanmean(clim))
        for name, p in (("persistence", X[:, fidx["loss_l1"]]), ("neighbourhood", X[:, fidx["nb3.5km_l1"]]),
                        ("climatology", clim)):
            for prot in ("fixed", "rolling"):
                record(rows, prot, name, Y, p, d)

    # fixed origin
    train = list(range(C.FIRST_TARGET, 2019))
    model = fit(train, base)
    for Y in TEST:
        p, d = predict(model, Y, base)
        np.save(PRED / f"fixed_xgb_{Y}.npy", p.astype(np.float32))
        record(rows, "fixed", "xgb", Y, p, d)

    # rolling origin with ablations
    for Y in TEST + [C.FORECAST_YEAR]:
        train = list(range(C.FIRST_TARGET, Y))
        for vname, cols in variants.items():
            if Y == C.FORECAST_YEAR and vname != "xgb":
                continue
            if vname == "xgb_oracle_weather" and Y == C.FORECAST_YEAR:
                continue
            model = fit(train, cols)
            p, d = predict(model, Y, cols)
            if vname == "xgb":
                np.save(PRED / f"rolling_xgb_{Y}.npy", p.astype(np.float32))
            if Y in TEST:
                record(rows, "rolling", vname, Y, p, d)
        pd.DataFrame(rows).to_csv(C.OUT / "scores_xgb.csv", index=False)
    model.save_model(str(C.OUT / "xgb_forecast_2026.json"))

    # SHAP on the forecast model (trained on 2004-2025), explaining the 2026 forecast
    import shap
    d = load(C.FORECAST_YEAR)
    rng = np.random.default_rng(1)
    ok = np.flatnonzero(d["ok"])
    s = rng.choice(ok, 20000, replace=False)
    Xs = d["X"][s][:, base].astype(np.float32)
    sv = shap.TreeExplainer(model).shap_values(Xs)
    imp = pd.DataFrame({"feature": [feat[i] for i in base], "group": [groups[feat[i]] for i in base],
                        "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(C.OUT / "shap_importance.csv", index=False)
    np.savez_compressed(C.OUT / "shap_values.npz", shap=sv.astype(np.float32), X=Xs, names=np.array([feat[i] for i in base]))
    print(imp.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
