"""Classical tabular baselines (Linear/Logistic and LightGBM) for Week 2 benchmarking (Day 6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

from orderpulse.core.logging import get_logger
from orderpulse.models.calibration import ece
from orderpulse.models.dataset import DensePreprocessor

logger = get_logger(__name__)


def evaluate_predictions(
    delay_true: ArrayLike,
    delay_pred: ArrayLike,
    breach_true: ArrayLike,
    breach_prob: ArrayLike,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute all Week 2 offline regression, classification, and calibration metrics (Section 2.2).

    Args:
        delay_true: True delay in minutes.
        delay_pred: Predicted delay in minutes.
        breach_true: Binary SLA breach labels.
        breach_prob: Predicted SLA breach probabilities in ``[0, 1]``.
        threshold: Decision threshold for Precision / Recall / F1.

    Returns:
        Dictionary with ``mae``, ``rmse``, ``pr_auc``, ``roc_auc``, ``f1``,
        ``precision``, ``recall``, and ``ece``.
    """
    y_reg = np.asarray(delay_true, dtype=np.float64)
    p_reg = np.asarray(delay_pred, dtype=np.float64)
    y_cls = np.asarray(breach_true, dtype=np.int64)
    p_cls = np.clip(np.asarray(breach_prob, dtype=np.float64), 0.0, 1.0)
    pred_cls = (p_cls >= threshold).astype(np.int64)

    has_both = len(np.unique(y_cls)) > 1
    pr_auc = float(average_precision_score(y_cls, p_cls)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_cls, p_cls)) if has_both else 0.5

    return {
        "mae": round(float(mean_absolute_error(y_reg, p_reg)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_reg, p_reg))), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(float(f1_score(y_cls, pred_cls, zero_division=0)), 4),
        "precision": round(float(precision_score(y_cls, pred_cls, zero_division=0)), 4),
        "recall": round(float(recall_score(y_cls, pred_cls, zero_division=0)), 4),
        "ece": round(float(ece(y_cls, p_cls)), 4),
    }


@dataclass(frozen=True)
class BaselineOutput:
    """Predictions and metrics returned by a baseline model pair."""

    name: str
    backend: str
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_delay_pred: NDArray[np.float64]
    test_breach_prob: NDArray[np.float64]


def train_linear_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preproc: DensePreprocessor,
) -> BaselineOutput:
    """Train Ridge (delay_min) + LogisticRegression (sla_breach) baseline on dense features.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        test_df: Test split DataFrame.
        preproc: Fitted ``DensePreprocessor``.

    Returns:
        ``BaselineOutput`` with validation and test metrics.
    """
    x_tr = preproc.transform(train_df)
    x_va = preproc.transform(val_df)
    x_te = preproc.transform(test_df)

    y_reg_tr = train_df["delay_min"].to_numpy(dtype=np.float64)
    y_cls_tr = train_df["sla_breach"].to_numpy(dtype=np.int64)

    reg = Ridge(alpha=10.0)
    reg.fit(x_tr, y_reg_tr)

    if len(np.unique(y_cls_tr)) > 1:
        clf = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)
        clf.fit(x_tr, y_cls_tr)
        val_prob = clf.predict_proba(x_va)[:, 1].astype(np.float64)
        test_prob = clf.predict_proba(x_te)[:, 1].astype(np.float64)
    else:
        const_p = float(y_cls_tr.mean())
        val_prob = np.full(len(val_df), const_p, dtype=np.float64)
        test_prob = np.full(len(test_df), const_p, dtype=np.float64)

    val_reg = reg.predict(x_va).astype(np.float64)
    test_reg = reg.predict(x_te).astype(np.float64)

    val_m = evaluate_predictions(val_df["delay_min"], val_reg, val_df["sla_breach"], val_prob)
    test_m = evaluate_predictions(test_df["delay_min"], test_reg, test_df["sla_breach"], test_prob)
    logger.info(
        "Linear baseline | test MAE=%.3f RMSE=%.3f PR-AUC=%.3f",
        test_m["mae"],
        test_m["rmse"],
        test_m["pr_auc"],
    )
    return BaselineOutput(
        name="baseline_linear",
        backend="Ridge + LogisticRegression",
        val_metrics=val_m,
        test_metrics=test_m,
        test_delay_pred=test_reg,
        test_breach_prob=test_prob,
    )


def train_lgbm_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preproc: DensePreprocessor,
    seed: int = 42,
) -> BaselineOutput:
    """Train LightGBM regressor + classifier baseline (falls back to HistGBDT if lightgbm absent).

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        test_df: Test split DataFrame.
        preproc: Fitted ``DensePreprocessor``.
        seed: Deterministic random seed.

    Returns:
        ``BaselineOutput`` with validation and test metrics.
    """
    x_tr = preproc.transform(train_df)
    x_va = preproc.transform(val_df)
    x_te = preproc.transform(test_df)

    y_reg_tr = train_df["delay_min"].to_numpy(dtype=np.float64)
    y_cls_tr = train_df["sla_breach"].to_numpy(dtype=np.int64)

    reg: Any
    clf: Any
    backend: str
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        reg = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
        backend = "LightGBM"
    except ImportError:
        reg = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=6, random_state=seed
        )
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=6, random_state=seed
        )
        backend = "HistGradientBoosting (LightGBM fallback)"

    reg.fit(x_tr, y_reg_tr)
    val_reg = np.asarray(reg.predict(x_va), dtype=np.float64)
    test_reg = np.asarray(reg.predict(x_te), dtype=np.float64)

    if len(np.unique(y_cls_tr)) > 1:
        clf.fit(x_tr, y_cls_tr)
        val_prob = np.asarray(clf.predict_proba(x_va)[:, 1], dtype=np.float64)
        test_prob = np.asarray(clf.predict_proba(x_te)[:, 1], dtype=np.float64)
    else:
        const_p = float(y_cls_tr.mean())
        val_prob = np.full(len(val_df), const_p, dtype=np.float64)
        test_prob = np.full(len(test_df), const_p, dtype=np.float64)

    val_m = evaluate_predictions(val_df["delay_min"], val_reg, val_df["sla_breach"], val_prob)
    test_m = evaluate_predictions(test_df["delay_min"], test_reg, test_df["sla_breach"], test_prob)
    logger.info(
        "GBDT baseline (%s) | test MAE=%.3f RMSE=%.3f PR-AUC=%.3f",
        backend,
        test_m["mae"],
        test_m["rmse"],
        test_m["pr_auc"],
    )
    return BaselineOutput(
        name="baseline_lgbm",
        backend=backend,
        val_metrics=val_m,
        test_metrics=test_m,
        test_delay_pred=test_reg,
        test_breach_prob=test_prob,
    )
