import numpy as np
import torch

from src.convlstm import ForestConvLSTM
from src.data import group
from src.evaluate import capture, scores
from src.features import box_sum


def test_box_sum_counts_window():
    a = np.zeros((9, 9)); a[4, 4] = 1
    s = box_sum(a, 3)
    assert np.isclose(s[3:6, 3:6], 1).all() and np.isclose(s.sum(), 9)


def test_capture_perfect_ranking():
    y = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    R = np.ones(10)
    assert np.isclose(capture(y, y, R, 0.10), 1.0)


def test_scores_keys_and_perfect_forecast():
    rng = np.random.default_rng(0)
    y = rng.beta(0.3, 8, 1000)
    s = scores(y, y, np.ones(1000))
    assert np.isclose(s["r2"], 1) and np.isclose(s["pred_total_ratio"], 1) and s["auc"] > 0.99


def test_feature_groups():
    assert group("loss_l1") == "loss_history" and group("nb3.5km_l2") == "loss_history"
    assert group("cwb_12_l1") == "climate" and group("t_jja_y0") == "oracle_weather"
    assert group("nbr_l1") == "modis" and group("dndvi_l1") == "modis" and group("grace_l1") == "grace" and group("elevation") == "site"


def test_convlstm_shapes():
    m = ForestConvLSTM(c_dyn=14, c_static=11, hidden=8)
    out = m(torch.zeros(2, 4, 14, 32, 32), torch.zeros(2, 11, 32, 32))
    assert out.shape == (2, 32, 32)
