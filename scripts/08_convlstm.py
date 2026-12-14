"""Step 8: train the ConvLSTM (fixed origin: targets 2005-2017 train, 2018 validation, 2019-2025 test)
and forecast 2026 with a model retrained on all years up to 2025 (same number of epochs).
Outputs: outputs/preds/fixed_convlstm_{Y}.npy, rolling_convlstm_2026.npy, outputs/scores_convlstm.csv
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src import config as C
from src.convlstm import ForestConvLSTM
from src.data import load
from src.evaluate import scores
from src.features import MIN_REMAIN, Builder

T = 4
PATCH = 64
STEPS = int(os.environ.get("STEPS", 60))       # batches per epoch
EPOCHS = int(os.environ.get("EPOCHS", 30))
HOT_SHARE = 0.5                                # share of patches that must contain a loss hotspot
torch.manual_seed(0)
torch.set_num_threads(8)


def fields(b):
    """Dynamic (years, C, NY, NX) and static (C, NY, NX) grids, standardised."""
    yrs = C.HANSEN_YEARS
    n_dyn = 2 + len(b.clim_names) + 4
    dyn = np.empty((len(yrs), n_dyn, C.NY, C.NX), np.float32)   # filled in place: ~3 GB, no float64 copies
    for Y in yrs:
        k = b.i(Y)
        ch = [b.frac(Y), b.remaining(Y + 1) / 514.0 if Y < yrs[-1] else (b.remaining(Y) - b.loss[k]) / 514.0]
        ch += [b.clim[k, n] for n in range(len(b.clim_names))]
        ch += [b.ndvi[k], b.nbr[k], b.lst[k], b.grace[k]]
        for j, a in enumerate(ch):
            dyn[k, j] = a
    st = np.stack([b.static[k] for k in ("elevation", "slope", "northness", "ruggedness", "sand", "clay", "soc")]
                  + [b.winter_ndvi, b.evergreen, b.p_annual, b.t_annual]).astype(np.float32)
    forest = (b.forest2000 >= 100) & b.germany
    np.sqrt(np.clip(dyn[:, 0], 0, 1, out=dyn[:, 0]), out=dyn[:, 0])   # loss fractions are very skewed

    def norm(a):
        """Standardise channel axis 1 over forest cells (and all years for dynamic fields), in place."""
        for j in range(a.shape[-3]):
            v = a[..., j, :, :]
            vals = v[..., forest]
            m, s = np.nanmean(vals), np.nanstd(vals) + 1e-6
            v -= m
            v /= s
            np.nan_to_num(v, copy=False, nan=0.0)
        return a
    return torch.from_numpy(norm(dyn)), torch.from_numpy(norm(st)), forest


def target(b, Y):
    R = b.remaining(Y)
    ok = (R >= MIN_REMAIN) & (b.forest2000 >= 100) & b.germany
    return torch.from_numpy(b.frac(Y).astype(np.float32)), torch.from_numpy((R * ok).astype(np.float32))


def sample(dyn, st, tgt, years, forest, n, rng):
    yrs = np.asarray(years)
    pw = 0.5 ** ((yrs.max() - yrs) / 4.0)           # same 4-year half-life as the XGBoost weights
    ys = rng.choice(yrs, n, p=pw / pw.sum())
    out = []
    while len(out) < n:
        r, c = rng.integers(0, C.NY - PATCH), rng.integers(0, C.NX - PATCH)
        if forest[r:r + PATCH, c:c + PATCH].mean() < 0.25:
            continue
        Y = ys[len(out)]
        k = Y - C.HANSEN_YEARS[0]
        y, w = tgt[Y]
        # the target is very sparse: half of the patches must contain a hotspot so every batch carries signal
        # (cells keep their R weights, so this changes which places are seen, not how cells are weighted)
        if len(out) < n * HOT_SHARE and y[r:r + PATCH, c:c + PATCH].max() < 0.05:
            continue
        out.append((dyn[k - T:k, :, r:r + PATCH, c:c + PATCH], st[:, r:r + PATCH, c:c + PATCH],
                    y[r:r + PATCH, c:c + PATCH], w[r:r + PATCH, c:c + PATCH]))
    return [torch.stack(z) for z in zip(*out)]


def loss_fn(logit, y, w):
    l = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    return (l * w).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def predict_grid(model, dyn, st, Y, tile=256, pad=16):
    model.eval()
    k = Y - C.HANSEN_YEARS[0]
    out = torch.zeros(C.NY, C.NX)
    for r in range(0, C.NY, tile):
        for c in range(0, C.NX, tile):
            r0, c0 = max(0, r - pad), max(0, c - pad)
            r1, c1 = min(C.NY, r + tile + pad), min(C.NX, c + tile + pad)
            p = torch.sigmoid(model(dyn[None, k - T:k, :, r0:r1, c0:c1], st[None, :, r0:r1, c0:c1]))[0]
            out[r:r + tile, c:c + tile] = p[r - r0:r - r0 + min(tile, C.NY - r), c - c0:c - c0 + min(tile, C.NX - c)]
    return out.numpy()


def train(dyn, st, tgt, train_years, val_year, forest, epochs, seed=0):
    rng = np.random.default_rng(seed)
    model = ForestConvLSTM(dyn.shape[1], st.shape[0])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    val = sample(dyn, st, tgt, [val_year], forest, 96, np.random.default_rng(99)) if val_year else None
    best, best_state, hist = np.inf, None, []
    for ep in range(epochs):
        model.train()
        t0, tl = time.time(), []
        for _ in range(STEPS):
            d, s, y, w = sample(dyn, st, tgt, train_years, forest, 16, rng)
            opt.zero_grad()
            l = loss_fn(model(d, s), y, w)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(l.item())
        sched.step()
        msg = f"epoch {ep + 1} train {np.mean(tl):.4f}"
        if val:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(model(val[0][i:i + 16], val[1][i:i + 16]), val[2][i:i + 16], val[3][i:i + 16]).item()
                              for i in range(0, 96, 16)])
            hist.append(vl)
            msg += f" val {vl:.4f}"
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        print(msg, f"{time.time() - t0:.0f}s", flush=True)
    if best_state:
        model.load_state_dict(best_state)
    return model, hist


def main():
    b = Builder()
    dyn, st, forest = fields(b)
    tgt = {Y: target(b, Y) for Y in range(C.FIRST_TARGET + 1, C.LAST_TARGET + 1)}
    pred_dir = C.OUT / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    epochs = EPOCHS
    model, hist = train(dyn, st, tgt, list(range(2005, 2018)), 2018, forest, epochs)
    best_ep = int(np.argmin(hist)) + 1
    torch.save(model.state_dict(), C.OUT / "convlstm_fixed.pt")
    rows = []
    for Y in range(2019, 2026):
        g = predict_grid(model, dyn, st, Y)
        d = load(Y)
        p = g.ravel()[d["cells"]]
        np.save(pred_dir / f"fixed_convlstm_{Y}.npy", p.astype(np.float32))
        ok = d["ok"]
        rows.append({"protocol": "fixed", "model": "convlstm", "year": Y, **scores(p[ok], d["y"][ok], d["R"][ok])})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.OUT / "scores_convlstm.csv", index=False)
    print("retrain on 2005-2025 for", best_ep, "epochs", flush=True)
    full, _ = train(dyn, st, tgt, list(range(2005, 2026)), None, forest, best_ep, seed=1)
    torch.save(full.state_dict(), C.OUT / "convlstm_2026.pt")
    g = predict_grid(full, dyn, st, C.FORECAST_YEAR)
    np.save(pred_dir / "rolling_convlstm_2026.npy", g.ravel()[load(C.FORECAST_YEAR)["cells"]].astype(np.float32))


if __name__ == "__main__":
    main()
