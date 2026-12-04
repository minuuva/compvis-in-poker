"""Train the ablation pair: betting-only baseline vs baseline plus behavior.

The study's entire claim rests on the delta between these two models under
honest splits, so they share everything except the feature list: same
algorithm, same hyperparameters, same split, same seed.

Evaluation is leave-one-session-out (LOSO): fit on all sessions but one,
predict the held-out session, pool predictions across folds, and score the
pool. Whole sessions stay on one side of every split, and small datasets
still get every row scored out of fold.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pokertell.eval.metrics import ablation_report, single_report
from pokertell.eval.splits import session_holdout


@dataclass
class AblationResult:
    metrics: dict
    n_train: int
    n_test: int
    base_cols: list[str]
    behavior_cols: list[str]


def _make_model(kind: str):
    if kind == "logreg":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=1.0)),
            ]
        )
    if kind == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
        )
    raise ValueError(f"unknown model kind: {kind}")


def loso_predictions(
    df: pd.DataFrame,
    label_col: str,
    cols: list[str],
    session_col: str = "session_id",
    model_kind: str = "logreg",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Pooled out-of-fold predictions via leave-one-session-out.

    Returns (y_true, p, skipped_sessions). A fold is skipped when its
    training side has a single class (nothing to fit).
    """
    ys, ps, skipped = [], [], []
    for session in sorted(df[session_col].unique()):
        train = df[df[session_col] != session]
        test = df[df[session_col] == session]
        if train[label_col].nunique() < 2 or len(test) == 0:
            skipped.append(session)
            continue
        model = _make_model(model_kind)
        model.fit(train[cols], train[label_col].astype(int).to_numpy())
        ys.append(test[label_col].astype(int).to_numpy())
        ps.append(model.predict_proba(test[cols])[:, 1])
    if not ys:
        return np.array([]), np.array([]), skipped
    return np.concatenate(ys), np.concatenate(ps), skipped


def loso_baseline(
    df: pd.DataFrame,
    label_col: str,
    cols: list[str],
    session_col: str = "session_id",
    model_kind: str = "logreg",
) -> dict:
    y, p, skipped = loso_predictions(df, label_col, cols, session_col, model_kind)
    if len(y) == 0:
        return {"error": "no scorable folds", "skipped": skipped}
    return {**single_report(y, p), "skipped_sessions": skipped}


def loso_ablation(
    df: pd.DataFrame,
    label_col: str,
    base_cols: list[str],
    behavior_cols: list[str],
    session_col: str = "session_id",
    model_kind: str = "logreg",
) -> dict:
    overlap = set(base_cols) & set(behavior_cols)
    if overlap:
        raise ValueError(f"leakage guard: columns in both groups: {sorted(overlap)}")
    y, p_base, skipped = loso_predictions(df, label_col, base_cols, session_col, model_kind)
    y2, p_full, _ = loso_predictions(
        df, label_col, base_cols + behavior_cols, session_col, model_kind
    )
    if len(y) == 0 or len(y) != len(y2):
        return {"error": "no scorable folds", "skipped": skipped}
    return {**ablation_report(y, p_base, p_full), "skipped_sessions": skipped}


def run_ablation(
    df: pd.DataFrame,
    label_col: str,
    base_cols: list[str],
    behavior_cols: list[str],
    session_col: str = "session_id",
    model_kind: str = "logreg",
    test_frac: float = 0.25,
    seed: int = 7,
) -> AblationResult:
    """Fit baseline and full models on a session-held-out split; report the delta.

    Start with logreg: with a few hundred decisions and weak signal, a linear
    model is the honest default and XGBoost is the robustness check, not the
    headline.
    """
    overlap = set(base_cols) & set(behavior_cols)
    if overlap:
        raise ValueError(f"leakage guard: columns in both groups: {sorted(overlap)}")

    train_idx, test_idx = session_holdout(df, session_col, test_frac=test_frac, seed=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    y_train = train[label_col].to_numpy()
    y_test = test[label_col].to_numpy()

    base_model = _make_model(model_kind)
    base_model.fit(train[base_cols], y_train)
    p_base = base_model.predict_proba(test[base_cols])[:, 1]

    full_cols = base_cols + behavior_cols
    full_model = _make_model(model_kind)
    full_model.fit(train[full_cols], y_train)
    p_full = full_model.predict_proba(test[full_cols])[:, 1]

    metrics = ablation_report(np.asarray(y_test, dtype=int), p_base, p_full)
    return AblationResult(
        metrics=metrics,
        n_train=len(train),
        n_test=len(test),
        base_cols=base_cols,
        behavior_cols=behavior_cols,
    )
