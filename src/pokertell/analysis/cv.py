"""Cross-validated predictions for the paper's two evaluation schemes.

Both return out-of-fold predictions with their session and hand, so any
metric (pooled AUC, session-stratified AUC, log loss) can be computed from
the same run, and permutation nulls can rerun the identical procedure.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

N_PCA = 32


def logreg(C: float = 1.0, penalty: str = "l2") -> Pipeline:
    """The paper's probe: median impute, standardize, logistic regression."""
    # saga keeps the intercept unpenalized under L1 (liblinear penalizes it).
    clf = (
        LogisticRegression(max_iter=1000, C=C)
        if penalty == "l2"
        else LogisticRegression(max_iter=20000, C=C, penalty="l1", solver="saga", tol=1e-6)
    )
    return Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)]
    )


def ridge() -> Pipeline:
    return Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("reg", Ridge())]
    )


class CappedPCA(BaseEstimator, TransformerMixin):
    """PCA to k components, capped by the training fold's rank."""

    def __init__(self, k: int = N_PCA):
        self.k = k

    def fit(self, X, y=None):
        k = min(self.k, X.shape[0] - 1, X.shape[1])
        self.pca_ = PCA(k, random_state=0).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def embedding_probe(
    embed_cols: list[str], extra_cols: list[str], regress: bool = False
) -> Callable[[], Pipeline]:
    """Frozen-DINOv2 probe: PCA(32) on embeddings fit on the training fold only.

    Logistic for binary targets; ridge for continuous equity (regress=True).
    """

    def make() -> Pipeline:
        parts = [
            (
                "emb",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("pca", CappedPCA(N_PCA))]
                ),
                embed_cols,
            )
        ]
        if extra_cols:
            parts.append(("bet", SimpleImputer(strategy="median"), extra_cols))
        return Pipeline(
            [
                ("cols", ColumnTransformer(parts)),
                ("scale", StandardScaler()),
                ("clf", Ridge() if regress else LogisticRegression(max_iter=2000, C=1.0)),
            ]
        )

    return make


@dataclass
class Preds:
    y: np.ndarray
    p: np.ndarray
    session: np.ndarray
    hand: np.ndarray
    fold: np.ndarray


def _fit_predict(make, train: pd.DataFrame, test: pd.DataFrame, cols, y_col, y_train, regress):
    model = make()
    if regress:
        model.fit(train[cols], y_train)
        return model.predict(test[cols])
    if len(np.unique(y_train)) < 2:
        return np.full(len(test), float(np.mean(y_train)))
    model.fit(train[cols], y_train.astype(int))
    return model.predict_proba(test[cols])[:, 1]


def loso(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    make: Callable[[], Pipeline] = logreg,
    y: np.ndarray | None = None,
    regress: bool = False,
) -> Preds:
    """Leave-one-session-out. `y` overrides the target (permutation nulls)."""
    df = df.reset_index(drop=True)
    yy = df[target].to_numpy(dtype=float) if y is None else np.asarray(y, dtype=float)
    sess = df["session_id"].to_numpy()
    p = np.full(len(df), np.nan)
    for s in sorted(np.unique(sess)):
        te = sess == s
        p[te] = _fit_predict(make, df[~te], df[te], cols, target, yy[~te], regress)
    return Preds(yy, p, sess, df["hand_id"].to_numpy(), sess)


def within(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    make: Callable[[], Pipeline] = logreg,
    seed: int | None = None,
    y: np.ndarray | None = None,
) -> Preds:
    """5-fold CV grouped by hand inside each session.

    seed=None reproduces the earlier preprint's procedure exactly (sklearn GroupKFold, which
    is deterministic); an integer seed shuffles the hand-to-fold assignment.
    """
    df = df.reset_index(drop=True)
    yy = df[target].to_numpy(dtype=float) if y is None else np.asarray(y, dtype=float)
    sess = df["session_id"].to_numpy()
    hand = df["hand_id"].to_numpy()
    p = np.full(len(df), np.nan)
    fold = np.empty(len(df), dtype=object)
    for s in sorted(np.unique(sess)):
        idx = np.nonzero(sess == s)[0]
        splitter = (
            GroupKFold(5) if seed is None else GroupKFold(5, shuffle=True, random_state=seed)
        )
        sub = df.iloc[idx]
        for k, (tr, te) in enumerate(splitter.split(sub, groups=hand[idx])):
            p[idx[te]] = _fit_predict(
                make, sub.iloc[tr], sub.iloc[te], cols, target, yy[idx[tr]], False
            )
            fold[idx[te]] = f"{s}#{k}"
    return Preds(yy, p, sess, hand, fold)
