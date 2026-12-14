"""Step 10: uncertainty of the forecast skill with a spatial block bootstrap.

Cells are grouped into 50 km x 50 km blocks; each replicate resamples blocks with replacement (the same blocks for
every test year), so the spatial autocorrelation of forest loss is kept inside a block. For every replicate we
compute AP and capture10 per year, average over 2019-2025, and take differences to persistence.
Outputs: outputs/bootstrap.csv (per model: mean, 95 % interval, share of replicates that beat persistence)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config as C
from src.data import load
from src.evaluate import HOTSPOT, capture

BLOCK = 100            # cells of 500 m -> 50 km
REPS = 1000
YEARS = range(2019, 2026)
MODELS = {"persistence": None, "neighbourhood": None, "xgb": "fixed_xgb", "convlstm": "fixed_convlstm",
          "ensemble": "fixed_ensemble", "xgb_rolling": "rolling_xgb"}


def year_data(Y):
    d = load(Y)
    names = [str(n) for n in d["names"]]
    ok = d["ok"]
    X = d["X"][ok]
    preds = {"persistence": X[:, names.index("loss_l1")].astype(np.float32),
             "neighbourhood": X[:, names.index("nb3.5km_l1")].astype(np.float32)}
    for m, f in MODELS.items():
        if f:
            preds[m] = np.load(C.OUT / "preds" / f"{f}_{Y}.npy")[ok]
    cells = d["cells"][ok]
    r, c = np.divmod(cells, C.NX)
    block = (r // BLOCK) * (C.NX // BLOCK + 1) + c // BLOCK
    return preds, d["y"][ok], d["R"][ok].astype(np.float64), block


class Ranked:
    """A forecast sorted once; metrics for any re-weighting of the cells are then O(n) without sorting.

    Resampling blocks with replacement is the same as giving every cell the weight R x (times its block was drawn),
    so a replicate only changes the weights, never the ranking."""

    def __init__(self, p, y, R, block):
        o = np.argsort(-p, kind="stable")
        ps = p[o]
        self.last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]   # end of each group of tied scores
        self.hot, self.y, self.R, self.block = (y[o] >= HOTSPOT), y[o], R[o], block[o]

    def metrics(self, mult):
        w = self.R * mult[self.block]
        tp = np.cumsum(w * self.hot)[self.last]
        fp = np.cumsum(w * ~self.hot)[self.last]
        n = tp + fp                                              # 0 where all cells of a score group were not drawn
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        rec = tp / tp[-1]
        ap = np.sum(np.diff(np.r_[0, rec]) * prec)           # same step formula as sklearn
        area = np.cumsum(w) / w.sum()
        k = np.searchsorted(area, 0.10)
        lost = self.y * w
        return ap, lost[:k + 1].sum() / lost.sum()


def main():
    ranked, nblock = {}, 0
    for Y in YEARS:
        preds, y, R, block = year_data(Y)
        nblock = max(nblock, int(block.max()) + 1)
        for m in MODELS:
            ranked[Y, m] = Ranked(preds[m].astype(np.float64), y, R, block)
        check = average_precision_score(y >= HOTSPOT, preds["xgb"], sample_weight=R)
        assert abs(check - ranked[Y, "xgb"].metrics(np.ones(nblock + 1))[0]) < 1e-6, "fast AP differs from sklearn"
        assert abs(capture(preds["xgb"], y, R) - ranked[Y, "xgb"].metrics(np.ones(nblock + 1))[1]) < 1e-6
    present = np.unique(np.concatenate([r.block for r in ranked.values()]))
    rng = np.random.default_rng(0)
    out = []
    for rep in range(REPS + 1):
        mult = np.zeros(nblock + 1)
        if rep == 0:                                            # rep 0 = the observed sample
            mult[present] = 1
        else:
            np.add.at(mult, rng.choice(present, len(present)), 1)
        res = {m: [] for m in MODELS}
        for Y in YEARS:
            for m in MODELS:
                res[m].append(ranked[Y, m].metrics(mult))
        out.append({f"{m}_{k}": np.mean([v[i] for v in res[m]]) for m in MODELS for i, k in enumerate(("ap", "cap10"))})
        if rep % 100 == 0:
            print(rep, {k: round(v, 3) for k, v in out[-1].items()}, flush=True)
    df = pd.DataFrame(out)
    df.to_csv(C.OUT / "bootstrap_reps.csv", index=False)
    obs, boot = df.iloc[0], df.iloc[1:]
    rows = []
    for m in MODELS:
        for k in ("ap", "cap10"):
            diff = boot[f"{m}_{k}"] - boot[f"persistence_{k}"]
            rows.append({"model": m, "metric": k, "value": obs[f"{m}_{k}"],
                         "lo": boot[f"{m}_{k}"].quantile(0.025), "hi": boot[f"{m}_{k}"].quantile(0.975),
                         "diff_vs_persistence": obs[f"{m}_{k}"] - obs[f"persistence_{k}"],
                         "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975),
                         "p_better": (diff > 0).mean()})
    res = pd.DataFrame(rows)
    res.to_csv(C.OUT / "bootstrap.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
