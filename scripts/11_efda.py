"""Step 11: independent reference - European Forest Disturbance Atlas (EFDA) v3.0 on the 500 m grid.

EFDA (Viana-Soto & Senf; Landsat, 30 m, EPSG:3035, 1985-2024) maps annual forest disturbances and attributes each
one to an agent: 1 wind/bark beetle complex, 2 fire, 3 harvest. Both products share the LAEA projection, so every
30 m pixel is assigned to the 500 m cell that contains its centre and counted.
Outputs (data/grid/efda.npz):
  forest   (NY, NX)            EFDA forest land-use pixels per cell
  dist     (24, 3, NY, NX)     disturbed pixels per year 2001-2024 and agent (bark beetle/wind, fire, harvest)
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio
from rasterio.windows import Window

from src import config as C

SRC = C.DATA / "efda"
YEARS = list(range(2001, 2025))
FIRST_BAND = 2001 - 1985 + 1            # band 1 = 1985
NCELL = C.NY * C.NX
ROWS = 256


def extract(kind):
    with zipfile.ZipFile(SRC / "Germany.zip") as z:
        name = next(n for n in z.namelist() if Path(n).name.startswith(kind) and n.endswith(".tif"))
        out = SRC / Path(name).name
        if not out.exists():
            print("extracting", name, flush=True)
            with z.open(name) as f, open(out, "wb") as g:
                while chunk := f.read(1 << 24):
                    g.write(chunk)
    return out


def cells_of(src, r0, nrows):
    """500 m cell index of every 30 m pixel centre in a window (or -1 outside the grid)."""
    t = src.transform
    xs = t.c + (np.arange(src.width) + 0.5) * t.a
    ys = t.f + (np.arange(r0, r0 + nrows) + 0.5) * t.e
    col = np.floor((xs - C.X0) / C.RES).astype(np.int64)
    row = np.floor((C.Y1 - ys) / C.RES).astype(np.int64)
    okc, okr = (col >= 0) & (col < C.NX), (row >= 0) & (row < C.NY)
    idx = row[:, None] * C.NX + col[None, :]
    idx[~(okr[:, None] & okc[None, :])] = -1
    return idx


def main():
    agent_tif, mask_tif = extract("disturbance_agent_"), extract("forestlanduse_mask")
    forest = np.zeros(NCELL, np.int64)
    dist = np.zeros((len(YEARS), 3 * NCELL), np.int32)
    with rasterio.open(agent_tif) as ag, rasterio.open(mask_tif) as fm:
        assert ag.crs.to_epsg() == C.CRS and ag.transform == fm.transform, "EFDA layers do not align"
        print(ag.width, ag.height, ag.count, "bands", ag.res, flush=True)
        bands = list(range(FIRST_BAND, FIRST_BAND + len(YEARS)))
        for r0 in range(0, ag.height, ROWS):
            n = min(ROWS, ag.height - r0)
            idx = cells_of(ag, r0, n)
            inside = idx >= 0
            if not inside.any():
                continue
            w = Window(0, r0, ag.width, n)
            m = fm.read(1, window=w) == 1
            forest += np.bincount(idx[inside & m], minlength=NCELL)
            a = ag.read(bands, window=w)
            for k in range(len(YEARS)):
                sel = inside & (a[k] >= 1) & (a[k] <= 3)
                dist[k] += np.bincount((a[k][sel].astype(np.int64) - 1) * NCELL + idx[sel],
                                       minlength=3 * NCELL).astype(np.int32)
            if (r0 // ROWS) % 10 == 0:
                print(f"row {r0}/{ag.height}", flush=True)
    np.savez_compressed(C.GRID / "efda.npz", forest=forest.reshape(C.NY, C.NX).astype(np.int32),
                        dist=dist.reshape(len(YEARS), 3, C.NY, C.NX), years=np.array(YEARS))
    tot = dist.reshape(len(YEARS), 3, -1).sum(-1) * 0.03 ** 2
    for Y, t in zip(YEARS, tot):
        print(Y, "km2 beetle/wind %.0f fire %.0f harvest %.0f" % tuple(t))


if __name__ == "__main__":
    main()
