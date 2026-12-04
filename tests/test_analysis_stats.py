"""Checks for the clustered-CV statistics behind the paper numbers."""

import numpy as np
import pandas as pd

from pokertell.analysis import cv
from pokertell.analysis import stats as S


def test_stratified_auc_ignores_cross_stratum_offsets():
    # Perfect ranking inside each stratum; stratum 1 is shifted far down so
    # pooled AUC is dragged below 1 while stratified AUC is unaffected.
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([0.6, 0.7, 0.6, 0.7, 0.1, 0.2, 0.1, 0.2])
    s = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert S.stratified_auc(y, p, s) == 1.0
    assert S.auc(y, p) < 1.0


def test_stratified_auc_skips_single_class_strata():
    y = np.array([0, 1, 0, 0])
    p = np.array([0.2, 0.8, 0.9, 0.1])
    s = np.array([0, 0, 1, 1])
    assert S.stratified_auc(y, p, s) == 1.0


def test_permute_by_hand_preserves_session_rates_and_hand_patterns():
    rng = np.random.default_rng(0)
    sessions = np.repeat(["a", "b"], 12)
    hands = np.array([f"{s}{i // 2}" for s, i in zip(sessions, np.tile(np.arange(12), 2))])
    y = rng.integers(0, 2, len(hands)).astype(float)
    out = S.permute_by_hand(y, sessions, hands, np.random.default_rng(1))
    for s in ["a", "b"]:
        assert out[sessions == s].sum() == y[sessions == s].sum()
    before = sorted(tuple(y[hands == h]) for h in np.unique(hands))
    after = sorted(tuple(out[hands == h]) for h in np.unique(hands))
    assert before == after


def test_permutation_summary_add_one_p():
    null = np.array([0.4, 0.5, 0.6])
    out = S.permutation_summary(0.7, null)
    assert out["p_upper"] == 1 / 4
    assert out["p_lower"] == 1.0


def _noise_frame(n_sess=6, per=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_sess):
        rate = 0.15 + 0.1 * k
        for i in range(per):
            rows.append({
                "session_id": f"s{k}", "hand_id": f"s{k}#{i // 2}",
                "is_weak": float(rng.random() < rate), "x": rng.normal(),
            })
    return pd.DataFrame(rows)


def test_loso_intercept_artifact_pushes_pooled_auc_below_half():
    # No features at all: LOSO predictions are the training base rate, which
    # is anti-correlated with the held-out session's own base rate.
    df = _noise_frame().assign(c=0.0)
    pr = cv.loso(df, ["c"], "is_weak")
    assert S.auc(pr.y.astype(int), pr.p) < 0.5


def test_within_exact_split_is_deterministic():
    df = _noise_frame()
    a = cv.within(df, ["x"], "is_weak")
    b = cv.within(df, ["x"], "is_weak")
    assert np.allclose(a.p, b.p)
