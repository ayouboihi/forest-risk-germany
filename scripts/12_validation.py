"""Step 12: does Hansen loss measure natural disturbance, and do the forecasts hold against an independent map?

Uses the European Forest Disturbance Atlas v3.0 (step 11) on the same 500 m grid.
  A. National annual totals 2001-2024: Hansen loss vs EFDA disturbances by agent.
  B. Attribution: share of Hansen loss in cells that EFDA attributes to wind/bark beetle, fire or harvest that year.
  C. Forecast skill 2019-2024 against EFDA wind/bark-beetle disturbance as an independent target.
Outputs: outputs/efda_annual.csv, efda_attribution.csv, scores_efda.csv, fig_efda.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src import config as C
from src.data import load
from src.evaluate import scores

PX_EFDA = 0.03 ** 2                      # km2 per 30 m Landsat pixel (equal-area projection)
AGENTS = ("wind_bark_beetle", "fire", "harvest")
MIN_EFDA_FOREST = 50                     # EFDA forest pixels needed to score a cell
TEST = range(2019, 2025)                 # EFDA ends in 2024


def main():
    e = np.load(C.GRID / "efda.npz")
    t = np.load(C.GRID / "target.npz")
    years = [int(y) for y in e["years"]]
    dist, ef = e["dist"].astype(np.float64), e["forest"].astype(np.float64)
    germany = t["germany"]
    km2 = C.pixel_km2(C.cell_lat())
    hansen = t["loss"][: len(years)] * km2

    # A. national totals
    rows = []
    for k, Y in enumerate(years):
        r = {"year": Y, "hansen_km2": hansen[k][germany].sum()}
        for a, name in enumerate(AGENTS):
            r[f"efda_{name}_km2"] = dist[k, a][germany].sum() * PX_EFDA
        rows.append(r)
    ann = pd.DataFrame(rows)
    ann["efda_total_km2"] = ann[[f"efda_{a}_km2" for a in AGENTS]].sum(1)
    ann.to_csv(C.OUT / "efda_annual.csv", index=False)
    r_tot = pearsonr(ann.hansen_km2, ann.efda_total_km2).statistic
    r_bb = pearsonr(ann.hansen_km2, ann.efda_wind_bark_beetle_km2).statistic
    print(ann.round(0).to_string())
    print(f"annual totals: r(Hansen, EFDA all) = {r_tot:.2f}, r(Hansen, EFDA wind/bark beetle) = {r_bb:.2f}")

    # B. attribution of Hansen loss and cell-level agreement
    att = []
    forest = (t["forest2000"] >= 100) & germany & (ef >= MIN_EFDA_FOREST)
    for k, Y in enumerate(years):
        h = hansen[k][forest]
        d = dist[k][:, forest]
        dsum = d.sum(0)
        share = np.divide(d, dsum, out=np.zeros_like(d), where=dsum > 0)
        row = {"year": Y, "hansen_km2": h.sum(), "no_efda_disturbance": h[dsum == 0].sum() / h.sum()}
        for a, name in enumerate(AGENTS):
            row[name] = (h * share[a]).sum() / h.sum()
        hf = h / km2[forest]
        row["spearman_cells"] = spearmanr(hf, dsum).statistic
        att.append(row)
    att = pd.DataFrame(att)
    att.to_csv(C.OUT / "efda_attribution.csv", index=False)
    print(att.round(3).to_string())

    # C. forecast skill against EFDA wind/bark-beetle disturbance
    bb_frac = np.clip(dist[:, 0] / np.maximum(ef, 1), 0, 1)
    out = []
    for Y in TEST:
        k = Y - years[0]
        d = load(Y)
        names = [str(n) for n in d["names"]]
        cells = d["cells"]
        ok = d["ok"] & (ef.ravel()[cells] >= MIN_EFDA_FOREST)
        y = bb_frac[k].ravel()[cells][ok]
        R = ef.ravel()[cells][ok]
        X = d["X"][ok]
        preds = {"persistence (Hansen)": X[:, names.index("loss_l1")].astype(np.float32),
                 "neighbourhood (Hansen)": X[:, names.index("nb3.5km_l1")].astype(np.float32),
                 "persistence (EFDA)": bb_frac[k - 1].ravel()[cells][ok]}
        for m, f in (("xgb", "fixed_xgb"), ("convlstm", "fixed_convlstm"), ("ensemble", "fixed_ensemble"),
                     ("xgb_rolling", "rolling_xgb")):
            preds[m] = np.load(C.OUT / "preds" / f"{f}_{Y}.npy")[ok]
        for m, p in preds.items():
            s = scores(p.astype(np.float64), y, R)
            out.append({"year": Y, "model": m, **s})
            print(Y, m, {k2: round(float(v), 3) for k2, v in s.items()}, flush=True)
    sc = pd.DataFrame(out)
    sc.to_csv(C.OUT / "scores_efda.csv", index=False)
    print(sc.groupby("model")[["ap", "ap_random", "capture10", "spearman"]].mean().round(3).to_string())

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    a = ax[0]
    bottom = np.zeros(len(ann))
    for name, col in zip(AGENTS, ("#2b8a3e", "#e8590c", "#868e96")):
        a.bar(ann.year, ann[f"efda_{name}_km2"], bottom=bottom, color=col, label="EFDA " + name.replace("wind_bark_beetle", "wind / bark beetle"))
        bottom += ann[f"efda_{name}_km2"].values
    a.plot(ann.year, ann.hansen_km2, "k-o", ms=3, label="Hansen canopy loss")
    a.set_ylabel("km² per year")
    a.set_title(f"Annual totals: r = {r_tot:.2f} with all EFDA disturbances, {r_bb:.2f} with wind / bark beetle", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    a = ax[1]
    for m, col, lw in (("persistence (Hansen)", "#adb5bd", 1), ("persistence (EFDA)", "#495057", 1), ("neighbourhood (Hansen)", "#74c0fc", 1),
                       ("xgb", "#d9480f", 2), ("convlstm", "#1c7ed6", 2), ("ensemble", "#7048e8", 2)):
        s = sc[sc.model == m]
        a.plot(s.year, s.ap, "-o", ms=3, color=col, lw=lw, label=m)
    s = sc[sc.model == "xgb"]
    a.plot(s.year, s.ap_random, "k:", lw=1, label="random")
    a.set_title("Skill against EFDA wind/bark-beetle hotspots (AP)", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.OUT / "fig_efda.png", dpi=150)


if __name__ == "__main__":
    main()
