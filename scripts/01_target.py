"""Step 1: annual forest-loss fraction on the 500 m national grid from Hansen GFC v1.13.

Every 30 m Hansen pixel with >= 30 % tree cover in 2000 is a forest pixel. For each 500 m cell (EPSG:3035)
we count the forest pixels and the pixels lost in every year 2001-2025.
Outputs (data/grid/target.npz):
  forest2000  (NY, NX)        number of forest pixels in 2000
  loss        (25, NY, NX)    number of forest pixels lost in year 2001..2025
  germany     (NY, NX)        cell centre inside Germany
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import Window

from src import config as C

TILES = ["60N_000E", "60N_010E", "50N_000E", "50N_010E"]
SRC = C.DATA / "hansen" / "Hansen_GFC-2025-v1.13_{}_{}.tif"
BBOX = (5.5, 47.0, 15.3, 55.2)          # lon/lat window that contains Germany
NYR = len(C.HANSEN_YEARS)


def main():
    C.GRID.mkdir(parents=True, exist_ok=True)
    tr = Transformer.from_crs(4326, C.CRS, always_xy=True)
    forest = np.zeros(C.NY * C.NX, np.int64)
    loss = np.zeros((NYR + 1) * C.NY * C.NX, np.int64)      # index 0 = no loss
    for tile in TILES:
        with rasterio.open(str(SRC).format("treecover2000", tile)) as tc, \
             rasterio.open(str(SRC).format("lossyear", tile)) as ly:
            t = tc.transform
            c0 = max(0, int((BBOX[0] - t.c) / t.a)); c1 = min(tc.width, int((BBOX[2] - t.c) / t.a) + 1)
            r0 = max(0, int((BBOX[3] - t.f) / t.e)); r1 = min(tc.height, int((BBOX[1] - t.f) / t.e) + 1)
            if c1 <= c0 or r1 <= r0:
                continue
            lon = t.c + (np.arange(c0, c1) + 0.5) * t.a
            step = 800
            for r in range(r0, r1, step):
                rr = min(step, r1 - r)
                w = Window(c0, r, c1 - c0, rr)
                cov = tc.read(1, window=w)
                yr = ly.read(1, window=w)
                ii, jj = np.nonzero(cov >= C.TREECOVER_MIN)
                if ii.size == 0:
                    continue
                lat = t.f + (r + ii + 0.5) * t.e
                x, y = tr.transform(lon[jj], lat)
                col = ((x - C.X0) // C.RES).astype(np.int64)
                row = ((C.Y1 - y) // C.RES).astype(np.int64)
                ok = (col >= 0) & (col < C.NX) & (row >= 0) & (row < C.NY)
                cell = row[ok] * C.NX + col[ok]
                forest += np.bincount(cell, minlength=forest.size)
                k = yr[ii[ok], jj[ok]].astype(np.int64)
                loss += np.bincount(k * forest.size + cell, minlength=loss.size)
            print(tile, "done", flush=True)
    loss = loss.reshape(NYR + 1, C.NY, C.NX)[1:]
    states = gpd.read_file(C.DATA / "geo" / "states.geojson").to_crs(C.CRS)
    germany = rasterize(((g, 1) for g in states.geometry), out_shape=(C.NY, C.NX),
                        transform=C.transform(), dtype="uint8").astype(bool)
    np.savez_compressed(C.GRID / "target.npz", forest2000=forest.reshape(C.NY, C.NX).astype(np.int32),
                        loss=loss.astype(np.int32), germany=germany, years=np.array(C.HANSEN_YEARS))
    f = forest.reshape(C.NY, C.NX)[germany]
    px = 0.0009                          # km2 per 30 m pixel (approx.)
    print(f"forest 2000 in Germany: {f.sum() * px:,.0f} km2")
    for y, l in zip(C.HANSEN_YEARS, loss):
        print(y, f"{l[germany].sum() * px:,.0f} km2")


if __name__ == "__main__":
    main()
