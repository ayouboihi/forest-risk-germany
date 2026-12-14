"""Loading the yearly feature tables and the feature groups."""
import numpy as np

from . import config as C

CLIM = ("p_mam", "p_jja", "cwb_gs", "cwb_12", "t_jja", "tmax_jja", "sm_jja", "hot_days", "cwb12_3yr")


def group(name):
    if name.endswith("_y0"):
        return "oracle_weather"
    if name.startswith(("loss_", "nb1", "nb3", "nb7", "forest_frac", "lost_frac")):
        return "loss_history"
    if name.startswith(CLIM):
        return "climate"
    if name.startswith("grace"):
        return "grace"
    if name.startswith(("ndvi", "nbr", "lst", "dndvi", "dnbr", "dlst", "winter_ndvi", "evergreen")):
        return "modis"
    return "site"


def load(year):
    d = np.load(C.DATA / "features" / f"{year}.npz")
    return {k: d[k] for k in d.files}


def names():
    return [str(n) for n in load(C.FIRST_TARGET)["names"]]


def stack(years, cols, sample_rate=None, seed=0):
    """Rows of the usable cells for several target years; optionally subsample cells without loss."""
    rng = np.random.default_rng(seed)
    Xs, ys, ws, yr = [], [], [], []
    for Y in years:
        d = load(Y)
        ok = d["ok"]
        w = d["R"].astype(np.float32)
        if sample_rate:
            keep = ok & ((d["y"] >= 0.01) | (rng.random(len(ok)) < sample_rate))
            w = np.where(d["y"] >= 0.01, w, w / sample_rate)
        else:
            keep = ok
        Xs.append(d["X"][keep][:, cols].astype(np.float32)); ys.append(d["y"][keep]); ws.append(w[keep])
        yr.append(np.full(keep.sum(), Y, np.int16))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(yr)
