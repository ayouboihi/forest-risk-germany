"""Project settings: grid, years and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
GRID = DATA / "grid"

# National analysis grid: ETRS89-LAEA (EPSG:3035), 500 m cells over Germany.
CRS = 3035
RES = 500
X0, X1 = 4_030_000, 4_672_000
Y0, Y1 = 2_684_000, 3_553_000
NX, NY = (X1 - X0) // RES, (Y1 - Y0) // RES     # 1284 x 1738 cells

HANSEN_YEARS = list(range(2001, 2026))           # Hansen GFC v1.13: loss years 2001-2025
TREECOVER_MIN = 30                               # % canopy cover in 2000 that counts as forest
FIRST_TARGET = 2004                              # first year predicted (needs 3 years of history)
LAST_TARGET = 2025
FORECAST_YEAR = 2026                             # true forecast, not yet observed


def transform():
    from rasterio.transform import from_origin
    return from_origin(X0, Y1, RES, RES)


def cell_lat():
    """Latitude of every grid cell centre (for the area of a Hansen pixel)."""
    import numpy as np
    from pyproj import Transformer
    xs = X0 + (np.arange(NX) + 0.5) * RES
    ys = Y1 - (np.arange(NY) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    return Transformer.from_crs(CRS, 4326, always_xy=True).transform(X, Y)[1]


def pixel_km2(lat):
    """Area of one 0.00025 deg Hansen pixel in km2."""
    import numpy as np
    return (0.00025 * 111.32) ** 2 * np.cos(np.radians(lat))
