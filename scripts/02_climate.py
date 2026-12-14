"""Step 2: yearly climate and drought features from the DWD 1 km monthly grids, on the 500 m grid.

Per year (1991-2025) and 1 km cell:
  p_mam, p_jja       spring / summer precipitation (mm)
  t_jja, tmax_jja    summer mean / mean daily maximum temperature (degC)
  cwb_gs             climatic water balance P - PET, April-September (mm)
  cwb_12             climatic water balance, October of the previous year to September (mm)
  sm_jja             summer soil moisture under grass (% of usable field capacity)
  hot_days           days with Tmax >= 30 degC
Every feature is standardised per cell against 1991-2020 (z-score; for cwb this is an SPEI-like index).
The long-term means of annual P and T are kept as static climate. Output: data/grid/climate.npz
"""
import gzip
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from src import config as C

D = C.DATA / "dwd"
YEARS = list(range(1991, 2026))
NORMAL = (1991, 2020)
STEM = {"p": "precipitation", "t": "air_temp_mean", "tx": "air_temp_max", "pet": "evapo_p", "sm": "soil_moist"}
SCALE = {"p": 1.0, "t": 0.1, "tx": 0.1, "pet": 0.1, "sm": 1.0}


def read(path):
    with gzip.open(path, "rt") as fh:
        head = [next(fh) for _ in range(6)]
        meta = {l.split()[0].upper(): float(l.split()[1]) for l in head}
        a = np.loadtxt(io.StringIO(fh.read()), dtype="float32")
    a[a <= meta["NODATA_VALUE"]] = np.nan
    return a, meta


def monthly(var):
    out = np.full((len(YEARS), 12, 866, 654), np.nan, np.float32)
    for i, y in enumerate(YEARS):
        for m in range(12):
            out[i, m] = read(D / f"grids_germany_monthly_{STEM[var]}_{y}{m + 1:02d}.asc.gz")[0] * SCALE[var]
    return out


def main():
    feats = {}
    p = monthly("p")
    feats["p_mam"] = p[:, 2:5].sum(1)
    feats["p_jja"] = p[:, 5:8].sum(1)
    p_ann = p.sum(1)
    pet = monthly("pet")
    cwb = p - pet
    feats["cwb_gs"] = cwb[:, 3:9].sum(1)
    prev = np.concatenate([np.full_like(cwb[:1, 9:], np.nan), cwb[:-1, 9:]])   # Oct-Dec of year-1
    feats["cwb_12"] = prev.sum(1) + cwb[:, :9].sum(1)
    del p, pet, cwb, prev
    t = monthly("t")
    feats["t_jja"] = t[:, 5:8].mean(1)
    t_ann = t.mean(1)
    del t
    feats["tmax_jja"] = monthly("tx")[:, 5:8].mean(1)
    feats["sm_jja"] = monthly("sm")[:, 5:8].mean(1)
    feats["hot_days"] = np.stack([read(D / f"grids_germany_annual_hot_days_{y}_17.asc.gz")[0] for y in YEARS])
    print("read all grids", flush=True)

    _, meta = read(D / "grids_germany_monthly_precipitation_202207.asc.gz")
    src_tr = from_origin(meta["XLLCORNER"], meta["YLLCORNER"] + meta["NROWS"] * 1000, 1000, 1000)
    yi = [YEARS.index(y) for y in C.HANSEN_YEARS]
    n0, n1 = YEARS.index(NORMAL[0]), YEARS.index(NORMAL[1]) + 1

    def to_grid(a):
        dst = np.full((C.NY, C.NX), np.nan, np.float32)
        reproject(np.nan_to_num(a, nan=-9999), dst, src_transform=src_tr, src_crs=31467, src_nodata=-9999,
                  dst_transform=C.transform(), dst_crs=C.CRS, dst_nodata=np.nan, resampling=Resampling.bilinear)
        return dst

    names = list(feats)
    z = np.zeros((len(yi), len(names), C.NY, C.NX), np.float16)
    for k, n in enumerate(names):
        a = feats[n]
        mu, sd = np.nanmean(a[n0:n1], 0), np.nanstd(a[n0:n1], 0)
        sd[sd < 1e-6] = np.nan
        for j, i in enumerate(yi):
            z[j, k] = to_grid((a[i] - mu) / sd)
        print(n, "done", flush=True)
    static = {"p_annual": to_grid(np.nanmean(p_ann[n0:n1], 0)), "t_annual": to_grid(np.nanmean(t_ann[n0:n1], 0))}
    np.savez_compressed(C.GRID / "climate.npz", z=z, names=np.array(names), years=np.array(C.HANSEN_YEARS), **static)


if __name__ == "__main__":
    main()
