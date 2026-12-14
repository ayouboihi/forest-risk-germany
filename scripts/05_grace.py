"""Step 5: GRACE/GRACE-FO terrestrial water storage (COST-G GravIS, 1 deg) as yearly April-September means,
bilinearly interpolated to the 500 m grid. Years without data (2001) stay NaN. Output: data/grid/grace.npz"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import xarray as xr
from pyproj import Transformer

from src import config as C

SRC = Path(C.ROOT).parent / "groundwater-drought-germany" / "data" / "processed" / "grace_de.nc"


def main():
    import shutil
    (C.DATA / "grace").mkdir(parents=True, exist_ok=True)
    local = C.DATA / "grace" / "grace_de.nc"
    if not local.exists():
        shutil.copy(SRC, local)
    ds = xr.open_dataset(local)
    tws = ds.tws * (100 if float(abs(ds.tws).max()) < 5 else 1)        # m -> cm if needed
    gs = tws.where(tws.time.dt.month.isin(range(4, 10)), drop=True)
    yearly = gs.groupby("time.year").mean()
    xs = C.X0 + (np.arange(C.NX) + 0.5) * C.RES
    ys = C.Y1 - (np.arange(C.NY) + 0.5) * C.RES
    X, Y = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(C.CRS, 4326, always_xy=True).transform(X, Y)
    out = np.full((len(C.HANSEN_YEARS), C.NY, C.NX), np.nan, np.float32)
    lon_da, lat_da = xr.DataArray(lon, dims=("y", "x")), xr.DataArray(lat, dims=("y", "x"))
    for k, yr in enumerate(C.HANSEN_YEARS):
        if yr in yearly.year:
            out[k] = yearly.sel(year=yr).interp(lon=lon_da, lat=lat_da).values
    np.savez_compressed(C.GRID / "grace.npz", tws=out, years=np.array(C.HANSEN_YEARS))
    print({yr: round(float(np.nanmean(out[k])), 2) for k, yr in enumerate(C.HANSEN_YEARS)})


if __name__ == "__main__":
    main()
