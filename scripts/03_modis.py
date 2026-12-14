"""Step 3: yearly summer vegetation and surface temperature from MODIS (Terra + Aqua), on the 500 m grid.

Per year 2001-2025 (June-August composites, median over all 16-day / 8-day products):
  ndvi     MOD13Q1/MYD13Q1 NDVI (250 m, averaged to 500 m)
  nbr      (NIR - MIR) / (NIR + MIR) with MODIS band 7 (2.1 um): canopy water and damage
  lst      MOD11A2/MYD11A2 daytime land-surface temperature (degC)
Plus one static layer: winter (December-February) NDVI 2001-2005, high for evergreen conifers.
Read from Microsoft Planetary Computer. Output: data/grid/modis.npz (one file per year cached in data/modis/)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import planetary_computer
import pystac_client
import stackstac
from rasterio.enums import Resampling

from src import config as C

CACHE = C.DATA / "modis"
BBOX_LL = (5.5, 47.0, 15.3, 55.2)
BOUNDS = (C.X0, C.Y0, C.X1, C.Y1)
VI = "250m_16_days_"


def cat():
    return pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                     modifier=planetary_computer.sign_inplace)


def stack(collection, assets, dt):
    items = cat().search(collections=[collection], bbox=BBOX_LL, datetime=dt).item_collection()
    return stackstac.stack(items, assets=assets, epsg=C.CRS, resolution=C.RES, bounds=BOUNDS, dtype="float32",
                           rescale=False, fill_value=np.float32(np.nan), resampling=Resampling.average)


def vi(dt):
    da = stack("modis-13Q1-061", [VI + "NDVI", VI + "NIR_reflectance", VI + "MIR_reflectance"], dt).compute()
    ndvi = da.sel(band=VI + "NDVI")
    nir, mir = da.sel(band=VI + "NIR_reflectance"), da.sel(band=VI + "MIR_reflectance")
    ok = (ndvi > -2000) & (nir > 0) & (mir > 0)
    nbr = ((nir - mir) / (nir + mir)).where(ok)
    return (ndvi.where(ok) / 1e4).median("time").values, nbr.median("time").values


def lst(dt):
    da = stack("modis-11A2-061", ["LST_Day_1km"], dt).compute()
    return (da.where(da > 7500) * 0.02 - 273.15).median("time").squeeze().values


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    # several workers can run at once: each claims a year with a lock file
    for y in C.HANSEN_YEARS:
        f = CACHE / f"modis_{y}.npz"
        lock = f.with_suffix(".lock")
        if f.exists() or lock.exists():
            continue
        lock.touch()
        dt = f"{y}-06-01/{y}-08-31"
        n, b = vi(dt)
        np.savez_compressed(f, ndvi=n.astype(np.float32), nbr=b.astype(np.float32), lst=lst(dt).astype(np.float32))
        lock.unlink()
        print(y, "ok", flush=True)
    if os.environ.get("WORKER_ONLY"):
        return
    f = CACHE / "winter_ndvi.npz"
    if not f.exists():
        w = [vi(f"{y}-12-01/{y + 1}-02-28")[0] for y in range(2001, 2006)]
        np.savez_compressed(f, winter_ndvi=np.nanmedian(np.stack(w), 0).astype(np.float32))
    arr = {k: np.stack([np.load(CACHE / f"modis_{y}.npz")[k] for y in C.HANSEN_YEARS]) for k in ("ndvi", "nbr", "lst")}
    np.savez_compressed(C.GRID / "modis.npz", years=np.array(C.HANSEN_YEARS),
                        winter_ndvi=np.load(CACHE / "winter_ndvi.npz")["winter_ndvi"], **arr)
    print("saved", {k: v.shape for k, v in arr.items()})


if __name__ == "__main__":
    main()
