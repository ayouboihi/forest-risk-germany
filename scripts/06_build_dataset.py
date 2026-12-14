"""Step 6: one feature table per target year 2004-2026 (2026 = forecast, no target yet).

Output: data/features/{year}.npz with X (cells x features, float16), y (loss fraction), ok (cell usable),
R (forest pixels standing at the start of the year), and the cell index on the grid.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import config as C
from src.features import Builder


def main():
    out = C.DATA / "features"
    out.mkdir(parents=True, exist_ok=True)
    b = Builder()
    years = [int(a) for a in sys.argv[1:]] or range(C.FIRST_TARGET, C.FORECAST_YEAR + 1)
    for Y in years:
        names, X, y, ok, R = b.year(Y)
        np.savez(out / f"{Y}.npz", X=X.astype(np.float16), y=(y if y is not None else np.full(len(X), np.nan)).astype(np.float32),
                 ok=ok, R=R.astype(np.int32), cells=b.cells, names=np.array(names))
        print(Y, X.shape, f"usable {ok.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
