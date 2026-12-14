"""Feature construction for the one-year-ahead forest-loss forecast.

For a target year Y every feature uses only information available at the end of year Y-1:
loss history and neighbourhood (Hansen), climate of Y-1 and Y-2 (DWD), MODIS vegetation of Y-1,
GRACE water storage of Y-1, and static site layers. Climate of Y itself is only used in the
"oracle weather" ablation (features ending in _y0), never in the forecast models.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from . import config as C

MIN_FOREST = 100      # Hansen pixels (>= 30 % cover) per 500 m cell, ~20 % forest cover
MIN_REMAIN = 50       # forest pixels still standing at the start of the target year


def box_sum(a, k):
    return uniform_filter(a.astype(np.float64), size=k, mode="constant") * k * k


class Builder:
    def __init__(self):
        g = C.GRID
        t = np.load(g / "target.npz")
        self.forest2000, self.loss, self.germany = t["forest2000"], t["loss"].astype(np.float32), t["germany"]
        self.cum = np.cumsum(self.loss, 0)
        c = np.load(g / "climate.npz")
        self.clim, self.clim_names = c["z"], [str(n) for n in c["names"]]
        self.p_annual, self.t_annual = c["p_annual"], c["t_annual"]
        m = np.load(g / "modis.npz")
        self.ndvi, self.nbr, self.lst = m["ndvi"], m["nbr"], m["lst"]
        self.winter_ndvi = m["winter_ndvi"]
        self.evergreen = self.winter_ndvi / np.nanmean(self.ndvi[:5], 0)
        s = np.load(g / "static.npz")
        self.static = {k: s[k] for k in s.files}
        self.grace = np.load(g / "grace.npz")["tws"]          # (years, NY, NX), cm, Apr-Sep mean
        self.cells = np.flatnonzero((self.forest2000 >= MIN_FOREST) & self.germany)
        self.rows, self.cols = np.unravel_index(self.cells, self.forest2000.shape)

    def i(self, year):
        return year - C.HANSEN_YEARS[0]

    def remaining(self, year):
        """Forest pixels standing at the start of `year`."""
        k = self.i(year)
        return self.forest2000 - (self.cum[k - 1] if k > 0 else 0)

    def frac(self, year):
        return self.loss[self.i(year)] / np.maximum(self.remaining(year), 1)

    def year(self, Y):
        """Feature matrix, target and mask for target year Y (Y may be FORECAST_YEAR, then y is None)."""
        f = {}
        R = self.remaining(Y)
        f["forest_frac"] = R / 514.0                         # ~514 Hansen pixels per 500 m cell
        f["lost_frac_cum"] = 1 - R / np.maximum(self.forest2000, 1)
        for lag in (1, 2, 3):
            f[f"loss_l{lag}"] = self.frac(Y - lag)
        for k, name in ((3, "1.5km"), (7, "3.5km"), (15, "7.5km")):
            for lag in (1, 2):
                num = box_sum(self.loss[self.i(Y - lag)], k)
                den = box_sum(self.remaining(Y - lag), k)
                f[f"nb{name}_l{lag}"] = num / np.maximum(den, 1)
        f["nb3.5km_forest"] = box_sum(R, 7) / (49 * 514.0)
        for lag in (1, 2):
            for n, name in enumerate(self.clim_names):
                f[f"{name}_l{lag}"] = self.clim[self.i(Y - lag), n].astype(np.float32)
        f["cwb12_3yr"] = np.mean([self.clim[self.i(Y - l), self.clim_names.index("cwb_12")].astype(np.float32)
                                  for l in (1, 2, 3)], 0)
        for n, name in enumerate(self.clim_names):            # ablation only: weather of the target year
            f[f"{name}_y0"] = (self.clim[self.i(Y), n].astype(np.float32) if Y in C.HANSEN_YEARS
                                else np.full(R.shape, np.nan, np.float32))    # unknown for the forecast year
        k1 = self.i(Y - 1)
        base = slice(max(0, k1 - 3), k1)
        for name, arr in (("ndvi", self.ndvi), ("nbr", self.nbr), ("lst", self.lst)):
            f[f"{name}_l1"] = arr[k1]
            f[f"d{name}_l1"] = arr[k1] - np.nanmean(arr[base], 0)
        f["grace_l1"] = self.grace[k1]
        f["grace_d3"] = self.grace[k1] - self.grace[max(0, k1 - 3)]
        f["winter_ndvi"], f["evergreen"] = self.winter_ndvi, self.evergreen
        f["p_annual"], f["t_annual"] = self.p_annual, self.t_annual
        f.update(self.static)
        names = list(f)
        X = np.stack([f[n][self.rows, self.cols] for n in names], 1).astype(np.float32)
        ok = R[self.rows, self.cols] >= MIN_REMAIN
        y = self.frac(Y)[self.rows, self.cols] if Y in C.HANSEN_YEARS else None
        return names, X, y, ok, R[self.rows, self.cols]
