"""Step 4: static site layers on the 500 m grid.

  elevation, slope, northness, ruggedness   Copernicus DEM GLO-90 (Planetary Computer), via a 100 m grid
  sand, clay, soc                           SoilGrids 2.0, 0-30 cm (depth-weighted 0-5, 5-15, 15-30 cm)
Output: data/grid/static.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import stackstac
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from src import config as C

BBOX_LL = (5.5, 47.0, 15.3, 55.2)
SG = "/vsicurl/https://files.isric.org/soilgrids/latest/data/{p}/{p}_{d}_mean.vrt"
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}


def block_mean(a, k):
    ny, nx = a.shape[0] // k, a.shape[1] // k
    return np.nanmean(a[:ny * k, :nx * k].reshape(ny, k, nx, k), axis=(1, 3))


def terrain():
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=["cop-dem-glo-90"], bbox=BBOX_LL).item_collection()
    da = stackstac.stack(items, assets=["data"], epsg=C.CRS, resolution=100, bounds=(C.X0, C.Y0, C.X1, C.Y1),
                         dtype="float32", rescale=False, fill_value=np.float32(np.nan), resampling=Resampling.bilinear)
    dem = da.max("time").squeeze().compute().values
    dy, dx = np.gradient(dem, 100)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    north = np.cos(np.arctan2(-dx, dy))
    k = C.RES // 100
    ny, nx = dem.shape[0] // k, dem.shape[1] // k
    rug = np.nanstd(dem[:ny * k, :nx * k].reshape(ny, k, nx, k), axis=(1, 3))
    return {"elevation": block_mean(dem, k), "slope": block_mean(slope, k),
            "northness": block_mean(north, k), "ruggedness": rug}


def soil(prop):
    out, wsum = 0, 0
    for d, w in DEPTHS.items():
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5"), \
             rasterio.open(SG.format(p=prop, d=d)) as src, \
             WarpedVRT(src, crs=f"EPSG:{C.CRS}", transform=C.transform(), width=C.NX, height=C.NY,
                       resampling=Resampling.average) as v:
            a = v.read(1).astype(np.float32)
            a[a <= 0] = np.nan
        out, wsum = out + w * a, wsum + w
        print(prop, d, flush=True)
    return out / wsum / 10.0        # g/kg -> % (sand, clay); dg/kg -> g/kg (soc)


def main():
    t = terrain()
    print("terrain", {k: v.shape for k, v in t.items()}, flush=True)
    s = {p: soil(p) for p in ("sand", "clay", "soc")}
    np.savez_compressed(C.GRID / "static.npz", **{k: v.astype(np.float32) for k, v in {**t, **s}.items()})


if __name__ == "__main__":
    main()
