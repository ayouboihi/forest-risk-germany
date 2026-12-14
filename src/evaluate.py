"""Skill metrics for loss-fraction forecasts, weighted by the standing forest of each cell."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

HOTSPOT = 0.05      # a cell loses >= 5 % of its standing forest in the year


def capture(pred, y, R, top=0.10):
    """Share of the observed lost area that falls into the `top` share of forest area ranked by forecast risk."""
    o = np.argsort(-pred)
    area = np.cumsum(R[o]) / R.sum()
    k = np.searchsorted(area, top)
    lost = y * R
    return lost[o][:k + 1].sum() / lost.sum()


def scores(pred, y, R):
    hot = y >= HOTSPOT
    lost = (y * R).sum()
    return {
        "spearman": spearmanr(pred, y).statistic,
        "r2": 1 - np.sum(R * (y - pred) ** 2) / np.sum(R * (y - np.average(y, weights=R)) ** 2),
        "auc": roc_auc_score(hot, pred) if 0 < hot.mean() < 1 else np.nan,
        "ap": average_precision_score(hot, pred, sample_weight=R) if hot.any() else np.nan,
        "ap_random": np.average(hot, weights=R),
        "capture10": capture(pred, y, R, 0.10),
        "pred_total_ratio": (pred * R).sum() / lost,
    }
