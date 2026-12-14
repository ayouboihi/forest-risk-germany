"""Step 13: layers for the interactive web map (docs/, GitHub Pages).

Every map (observed loss 2001-2025, hindcasts 2019-2025, forecast 2026) is reprojected from the 500 m LAEA grid
to Web Mercator and written as a small palette PNG with a transparent background, shown in Leaflet as an image
overlay. The panel data (national loss, skill, per-state forecast) go to docs/data/meta.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image
from pyproj import Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject

from src import config as C
from src.data import load

DOCS = C.ROOT / "docs"
LAYERS = DOCS / "layers"
PRED = C.OUT / "preds"
# class breaks of the loss fraction (share of the standing forest lost in a year)
BREAKS = [0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15]
MIN_REMAIN = 50


def palette():
    cm = colormaps["magma_r"]
    cols = [cm(0.04 + 0.92 * i / len(BREAKS)) for i in range(len(BREAKS) + 1)]
    return ["#%02x%02x%02x" % tuple(int(255 * c) for c in col[:3]) for col in cols]


class Warp:
    def __init__(self):
        src_bounds = (C.X0, C.Y0, C.X1, C.Y1)
        self.dst_tr, self.w, self.h = calculate_default_transform(C.CRS, 3857, C.NX, C.NY, *src_bounds, resolution=600)
        e = Transformer.from_crs(3857, 4326, always_xy=True)
        x0, y1 = self.dst_tr.c, self.dst_tr.f
        x1, y0 = x0 + self.w * self.dst_tr.a, y1 + self.h * self.dst_tr.e
        (w, s), (east, n) = e.transform(x0, y0), e.transform(x1, y1)
        self.bounds = [[round(s, 5), round(w, 5)], [round(n, 5), round(east, 5)]]

    def __call__(self, a):
        out = np.full((self.h, self.w), np.nan, np.float32)
        reproject(a.astype(np.float32), out, src_transform=C.transform(), src_crs=C.CRS, dst_transform=self.dst_tr,
                  dst_crs=3857, resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        return out


def save_png(a, path, cols):
    idx = np.where(np.isnan(a), 0, 1 + np.digitize(np.nan_to_num(a), BREAKS)).astype(np.uint8)
    im = Image.fromarray(idx, mode="P")
    pal = [0, 0, 0]
    for c in cols:
        pal += [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    im.save(path, optimize=True, transparency=0)


def grid(vals, cells):
    g = np.full(C.NY * C.NX, np.nan, np.float32)
    g[cells] = vals
    return g.reshape(C.NY, C.NX)


def main():
    LAYERS.mkdir(parents=True, exist_ok=True)
    (DOCS / "data").mkdir(exist_ok=True)
    warp, cols = Warp(), palette()
    t = np.load(C.GRID / "target.npz")
    f2000, loss, germany = t["forest2000"].astype(np.float32), t["loss"].astype(np.float32), t["germany"]
    cum = np.cumsum(loss, 0)
    base = (f2000 >= 100) & germany
    for k, Y in enumerate(C.HANSEN_YEARS):
        R = f2000 - (cum[k - 1] if k else 0)
        frac = np.where(base & (R >= MIN_REMAIN), loss[k] / np.maximum(R, 1), np.nan)
        save_png(warp(frac), LAYERS / f"obs_{Y}.png", cols)
    cells = load(2026)["cells"]
    for Y in range(2019, 2026):
        d = load(Y)
        p = np.where(d["ok"], np.load(PRED / f"fixed_ensemble_{Y}.npy"), np.nan)
        save_png(warp(grid(p, cells)), LAYERS / f"hind_{Y}.png", cols)
    d = load(2026)
    p = np.where(d["ok"], np.load(PRED / "rolling_ensemble_2026.npy"), np.nan)
    save_png(warp(grid(p, cells)), LAYERS / "forecast_2026.png", cols)

    hist = pd.read_csv(C.OUT / "loss_by_year.csv")
    states = pd.read_csv(C.OUT / "forecast_2026_states.csv")
    boot = pd.read_csv(C.OUT / "bootstrap.csv").set_index(["model", "metric"])
    sc = pd.read_csv(C.OUT / "scores.csv")
    fx = sc[sc.protocol == "fixed"]
    yearly = {m: fx[fx.model == m].sort_values("year").ap.round(3).tolist()
              for m in ("persistence", "xgb", "convlstm", "ensemble")}
    meta = {
        "bounds": warp.bounds, "breaks": BREAKS, "colors": cols,
        "loss": dict(zip(hist.year.astype(int).astype(str), hist.loss_km2.round(0).astype(int).tolist())),
        "forecast_total": round(float(states.expected_loss_km2_2026.sum())),
        "states": {r.state: [int(r.forest_km2), float(r.expected_loss_km2_2026), float(r.expected_loss_pct)]
                   for r in states.itertuples()},
        "skill": {m: {k: round(float(boot.loc[(m, k), "value"]), 3) for k in ("ap", "cap10")}
                  for m in ("persistence", "xgb", "convlstm", "ensemble", "xgb_rolling")},
        "ap_by_year": yearly,
    }
    (DOCS / "data" / "meta.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    gj = json.loads((C.DATA / "geo" / "states.geojson").read_text(encoding="utf-8"))
    for ft in gj["features"]:
        ft["properties"] = {"name": ft["properties"]["name"]}
    (DOCS / "data" / "states.geojson").write_text(json.dumps(gj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size = sum(f.stat().st_size for f in LAYERS.glob("*.png")) / 1e6
    print(f"{len(list(LAYERS.glob('*.png')))} layers, {size:.1f} MB, image {warp.w}x{warp.h}, bounds {warp.bounds}")


if __name__ == "__main__":
    main()
