"""Step 9: figures and summary tables for the README and the paper draft."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.data import load

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
PRED = C.OUT / "preds"
EXT = (C.X0, C.X1, C.Y0, C.Y1)
NAMES = {"persistence": "Persistence", "neighbourhood": "Neighbourhood (3.5 km)", "climatology": "Climatology",
         "xgb": "XGBoost", "convlstm": "ConvLSTM", "ensemble": "Ensemble (XGB + ConvLSTM)"}
COL = {"persistence": "#9aa0a6", "neighbourhood": "#6b7280", "climatology": "#c7c2b8", "xgb": "#d9480f",
       "convlstm": "#1c7ed6", "ensemble": "#7048e8"}


def grid(vals, cells):
    g = np.full(C.NY * C.NX, np.nan, np.float32)
    g[cells] = vals
    return g.reshape(C.NY, C.NX)


def states():
    return gpd.read_file(C.DATA / "geo" / "states.geojson").to_crs(C.CRS)


def loss_history():
    t = np.load(C.GRID / "target.npz")
    km2 = C.pixel_km2(C.cell_lat())
    g = t["germany"]
    area = np.array([(l * km2)[g].sum() for l in t["loss"]])
    forest = (t["forest2000"] * km2)[g].sum()
    df = pd.DataFrame({"year": C.HANSEN_YEARS, "loss_km2": area.round(1)})
    df.to_csv(C.OUT / "loss_by_year.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(df.year, df.loss_km2, color=["#d9480f" if y >= 2018 else "#adb5bd" for y in df.year])
    ax.set_ylabel("Tree-cover loss (km²)")
    ax.set_title(f"Annual tree-cover loss in Germany (Hansen GFC v1.13; forest 2000: {forest:,.0f} km²)", loc="left")
    ax.annotate("storm Kyrill", (2007, area[6]), (2004.2, area[6] * 1.25), arrowprops=dict(arrowstyle="-", lw=.6))
    ax.annotate("drought + bark beetle", (2020.5, area[20] * 1.02), (2011, area[20] * 0.95), arrowprops=dict(arrowstyle="-", lw=.6))
    fig.tight_layout(); fig.savefig(C.OUT / "fig_loss_history.png"); plt.close(fig)
    return df, forest


def ensemble_preds():
    for Y in range(2019, 2026):
        a, b = PRED / f"fixed_xgb_{Y}.npy", PRED / f"fixed_convlstm_{Y}.npy"
        if a.exists() and b.exists():
            np.save(PRED / f"fixed_ensemble_{Y}.npy", (np.load(a) + np.load(b)) / 2)
    a, b = PRED / "rolling_xgb_2026.npy", PRED / "rolling_convlstm_2026.npy"
    if a.exists() and b.exists():
        np.save(PRED / "rolling_ensemble_2026.npy", (np.load(a) + np.load(b)) / 2)


def all_scores():
    from src.evaluate import scores
    df = pd.read_csv(C.OUT / "scores_xgb.csv")
    extra = []
    for m in ("convlstm", "ensemble"):
        for Y in range(2019, 2026):
            f = PRED / f"fixed_{m}_{Y}.npy"
            if f.exists():
                d = load(Y); ok = d["ok"]; p = np.load(f)
                extra.append({"protocol": "fixed", "model": m, "year": Y, **scores(p[ok], d["y"][ok], d["R"][ok])})
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df.to_csv(C.OUT / "scores.csv", index=False)
    return df


def skill_figure(df):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (metric, label) in zip(axs, [("ap", "Average precision, hotspots (loss ≥ 5 %)"),
                                         ("capture10", "Share of lost area in top-10 % risk forest"),
                                         ("spearman", "Spearman rank correlation")]):
        for m in ("persistence", "neighbourhood", "climatology", "xgb", "convlstm", "ensemble"):
            s = df[(df.protocol == "fixed") & (df.model == m)]
            if len(s):
                ax.plot(s.year, s[metric], "-o", ms=3, color=COL[m], label=NAMES[m], lw=2 if m in ("xgb", "convlstm", "ensemble") else 1)
        if metric == "ap":
            s = df[(df.protocol == "fixed") & (df.model == "xgb")]
            ax.plot(s.year, s.ap_random, ":", color="k", lw=.8, label="Random")
        ax.set_title(label, loc="left", fontsize=9)
        ax.set_xticks(range(2019, 2026))
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Forecast skill one year ahead, models trained on 2004-2018 only", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(C.OUT / "fig_skill.png"); plt.close(fig)


def ablation_figure(df):
    r = df[df.protocol == "rolling"].pivot_table(index="model", values=["ap", "capture10", "spearman"], aggfunc="mean")
    order = ["xgb_history_only", "xgb_no_climate", "xgb_no_modis", "xgb_no_grace", "xgb", "xgb_oracle_weather"]
    r = r.reindex([o for o in order if o in r.index])
    r.to_csv(C.OUT / "ablation.csv")
    lab = {"xgb_history_only": "Loss history only", "xgb_no_climate": "Without climate", "xgb_no_modis": "Without MODIS",
           "xgb_no_grace": "Without GRACE", "xgb": "Full forecast model", "xgb_oracle_weather": "+ weather of the target year (oracle)"}
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh([lab[i] for i in r.index], r.ap, color=["#d9480f" if i == "xgb" else "#adb5bd" for i in r.index])
    for i, v in enumerate(r.ap):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Mean average precision 2019-2025 (rolling origin)")
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(C.OUT / "fig_ablation.png"); plt.close(fig)
    return r


def shap_figure():
    imp = pd.read_csv(C.OUT / "shap_importance.csv")
    g = imp.groupby("group").mean_abs_shap.sum().sort_values()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    top = imp.head(15)[::-1]
    gcol = {"loss_history": "#d9480f", "climate": "#1c7ed6", "modis": "#2f9e44", "grace": "#0c8599", "site": "#868e96"}
    axs[0].barh(top.feature, top.mean_abs_shap, color=[gcol[x] for x in top.group])
    axs[0].set_title("Top 15 predictors (mean |SHAP|), 2026 forecast", loc="left", fontsize=9)
    axs[1].barh(g.index, g.values, color=[gcol[x] for x in g.index])
    axs[1].set_title("By group", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(C.OUT / "fig_shap.png"); plt.close(fig)
    return imp, g


def maps(best):
    st = states()
    cells = load(2026)["cells"]
    fig, axs = plt.subplots(2, 3, figsize=(12, 10))
    for col, Y in enumerate((2019, 2021, 2023)):
        d = load(Y)
        obs = grid(np.where(d["ok"], d["y"], np.nan), cells)
        pr = grid(np.load(PRED / f"fixed_{best}_{Y}.npy"), cells)
        for row, (a, t) in enumerate(((obs, f"Observed loss {Y}"), (pr, f"Forecast for {Y} (made end of {Y - 1})"))):
            ax = axs[row, col]
            im = ax.imshow(a, extent=EXT, cmap="magma_r", vmin=0, vmax=0.15)
            st.boundary.plot(ax=ax, color="#555", lw=.3)
            ax.set_title(t, fontsize=9); ax.set_axis_off()
    fig.colorbar(im, ax=axs, shrink=0.5, label="Share of standing forest lost")
    fig.savefig(C.OUT / "fig_hindcast_maps.png", bbox_inches="tight"); plt.close(fig)

    f = PRED / f"rolling_{best}_2026.npy"
    if not f.exists():
        f = PRED / "rolling_xgb_2026.npy"
    risk = grid(np.load(f), cells)
    fig, ax = plt.subplots(figsize=(6.5, 8))
    im = ax.imshow(risk, extent=EXT, cmap="magma_r", vmin=0, vmax=0.10)
    st.boundary.plot(ax=ax, color="#555", lw=.4)
    ax.set_title("Forecast: share of standing forest lost in 2026", loc="left", fontsize=10); ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.6, label="Expected loss fraction")
    fig.savefig(C.OUT / "fig_forecast_2026.png", bbox_inches="tight"); plt.close(fig)


def states_table(best):
    """Expected 2026 loss per federal state (km2) from the forecast."""
    from rasterio.features import rasterize
    st = states()
    lab = rasterize(((g, i + 1) for i, g in enumerate(st.geometry)), out_shape=(C.NY, C.NX), transform=C.transform(), dtype="int16")
    d = load(2026)
    f = PRED / f"rolling_{best}_2026.npy"
    p = np.load(f if f.exists() else PRED / "rolling_xgb_2026.npy")
    km2 = C.pixel_km2(C.cell_lat()).ravel()[d["cells"]]
    s = lab.ravel()[d["cells"]]
    rows = []
    for i, name in enumerate(st.name):
        m = (s == i + 1) & d["ok"]
        forest = (d["R"][m] * km2[m]).sum()
        exp = (p[m] * d["R"][m] * km2[m]).sum()
        rows.append({"state": name, "forest_km2": round(forest), "expected_loss_km2_2026": round(exp, 1),
                     "expected_loss_pct": round(100 * exp / max(forest, 1), 2)})
    out = pd.DataFrame(rows).sort_values("expected_loss_pct", ascending=False)
    out.to_csv(C.OUT / "forecast_2026_states.csv", index=False)
    return out


def main():
    hist, forest = loss_history()
    ensemble_preds()
    df = all_scores()
    skill_figure(df)
    abl = ablation_figure(df)
    imp, g = shap_figure()
    fixed = df[df.protocol == "fixed"].groupby("model")[["ap", "capture10", "spearman", "r2", "pred_total_ratio"]].mean()
    print(fixed.round(3).to_string())
    best = fixed.ap.drop(["persistence", "neighbourhood", "climatology"], errors="ignore").idxmax()
    print("best model:", best)
    maps(best)
    print(states_table(best).to_string(index=False))
    print(abl.round(3).to_string())
    print(g.round(4).to_string())
    print(imp.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
