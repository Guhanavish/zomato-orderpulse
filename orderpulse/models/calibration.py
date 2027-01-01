"""Probability calibration (TemperatureScaler, ECE) and cost threshold (Sections 5.5 & 5.7)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from orderpulse.core.logging import get_logger

logger = get_logger(__name__)


def sigmoid(z: ArrayLike) -> NDArray[np.float64]:
    """Numerically stable logistic sigmoid.

    Args:
        z: Raw logit array.

    Returns:
        Float64 probabilities in ``(0, 1)``.
    """
    arr = np.clip(np.asarray(z, dtype=np.float64), -50.0, 50.0)
    out: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-arr))
    return out


def binary_nll(y_true: ArrayLike, y_prob: ArrayLike, eps: float = 1e-12) -> float:
    """Compute binary negative log-likelihood (cross-entropy).

    Args:
        y_true: Binary labels in ``{0, 1}``.
        y_prob: Predicted probabilities in ``[0, 1]``.
        eps: Probability clipping epsilon.

    Returns:
        Scalar mean NLL.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def ece(y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across ``M = n_bins`` equal-width bins (Section 5.5).

    Formula:
        ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)|

    Args:
        y_true: Ground-truth binary labels in ``{0, 1}``.
        y_prob: Predicted probabilities in ``[0, 1]``.
        n_bins: Number of equal-width bins (default 10).

    Returns:
        Scalar ECE in ``[0.0, 1.0]``.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(mask.sum())
        if count > 0:
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            total += (count / n) * abs(acc - conf)
    return round(float(total), 6)


def reliability_bins(y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Compute per-bin empirical accuracy and mean confidence for reliability diagrams.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted probabilities.
        n_bins: Number of equal-width bins (default 10).

    Returns:
        DataFrame with ``bin_center``, ``accuracy``, ``confidence``, and ``count``.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (p >= low) & (p <= high) if i == n_bins - 1 else (p >= low) & (p < high)
        cnt = int(mask.sum())
        rows.append(
            {
                "bin_center": float((low + high) / 2.0),
                "accuracy": float(y[mask].mean()) if cnt > 0 else float("nan"),
                "confidence": float(p[mask].mean()) if cnt > 0 else float("nan"),
                "count": cnt,
            }
        )
    return pd.DataFrame(rows)


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator: ``p_cal = sigmoid(z / T)`` (Section 5.5)."""

    def __init__(self, temperature: float = 1.0, logit_offset: float = 0.0) -> None:
        """Initialize scaler with positive temperature ``T`` and optional weighted-BCE offset.

        Args:
            temperature: Positive scalar temperature (default 1.0 = uncalibrated).
            logit_offset: Known prior shift ``log(pos_weight)`` subtracted before scaling.
        """
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive.")
        self.temperature: float = float(temperature)
        self.logit_offset: float = float(logit_offset)
        self.ece_before: float = 0.0
        self.ece_after: float = 0.0
        self.nll_before: float = 0.0
        self.nll_after: float = 0.0

    def fit(
        self, logits: ArrayLike, y_true: ArrayLike, pos_weight: float = 1.0
    ) -> TemperatureScaler:
        """Learn optimal ``T > 0`` on validation logits by minimizing NLL.

        When trained with weighted BCE (``pos_weight > 1``), removes the analytical
        ``log(pos_weight)`` prior shift before optimising temperature ``T``.

        Args:
            logits: Raw validation breach logits.
            y_true: Validation binary breach labels.
            pos_weight: Positive-class loss weight used during training (default 1.0).

        Returns:
            Fitted ``TemperatureScaler`` instance.
        """
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)

        p_before = sigmoid(z)
        self.nll_before = binary_nll(y, p_before)
        self.ece_before = ece(y, p_before)
        self.logit_offset = float(np.log(max(pos_weight, 1e-6)))
        z_adj = z - self.logit_offset

        def _objective(log_t: NDArray[np.float64]) -> float:
            temp = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
            return binary_nll(y, sigmoid(z_adj / temp))

        res = minimize(
            _objective,
            x0=np.array([0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-3.0, 3.0)],
        )
        self.temperature = float(np.exp(float(res.x[0])))

        p_after = self.predict_proba(z)
        self.nll_after = binary_nll(y, p_after)
        self.ece_after = ece(y, p_after)
        logger.info(
            "TemperatureScaler fitted: T=%.4f | NLL %.4f->%.4f | ECE %.4f->%.4f",
            self.temperature,
            self.nll_before,
            self.nll_after,
            self.ece_before,
            self.ece_after,
        )
        return self

    def predict_proba(self, logits: ArrayLike) -> NDArray[np.float64]:
        """Apply learned temperature scaling to raw logits.

        Args:
            logits: Raw breach logits.

        Returns:
            Calibrated breach probabilities in ``(0, 1)``.
        """
        z = np.asarray(logits, dtype=np.float64)
        return sigmoid((z - self.logit_offset) / self.temperature)

    def to_dict(self) -> dict[str, float]:
        """Serialize calibration parameters and before/after diagnostics."""
        return {
            "temperature": round(self.temperature, 6),
            "logit_offset": round(self.logit_offset, 6),
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TemperatureScaler:
        """Restore a ``TemperatureScaler`` from serialized dictionary."""
        scaler = cls(
            temperature=float(data["temperature"]),
            logit_offset=float(data.get("logit_offset", 0.0)),
        )
        scaler.nll_before = float(data.get("nll_before", 0.0))
        scaler.nll_after = float(data.get("nll_after", 0.0))
        scaler.ece_before = float(data.get("ece_before", 0.0))
        scaler.ece_after = float(data.get("ece_after", 0.0))
        return scaler

    def save(self, path: Path) -> None:
        """Write ``calibration.json`` to disk.

        Args:
            path: Destination JSON file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TemperatureScaler:
        """Load ``TemperatureScaler`` from ``calibration.json``.

        Args:
            path: Source JSON file path.

        Returns:
            Restored ``TemperatureScaler`` instance.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass(frozen=True)
class CostThresholdResult:
    """Cost-based decision threshold optimisation output (PRD Section 5.7)."""

    tau_star: float
    cost_at_tau_per_1000: float
    baseline_cost_per_1000: float
    savings_per_1000: float
    savings_pct: float
    curve: pd.DataFrame
    sensitivity: dict[str, dict[str, float]]


def compute_cost_per_1000(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    c_reactive: float = 95.0,
    c_proactive: float = 35.0,
    c_false_alarm: float = 12.0,
) -> float:
    """Compute expected refund/ops cost per 1,000 orders at threshold ``tau`` (Section 5.7).

    Formula:
        Cost(tau) = FN(tau) * C_reactive + FP(tau) * C_false_alarm + TP(tau) * C_proactive

    Args:
        y_true: Binary SLA breach labels.
        y_prob: Calibrated SLA breach probabilities.
        threshold: Alerting threshold ``tau``.
        c_reactive: Cost of reactive breach (default INR 95).
        c_proactive: Cost of proactive handling (default INR 35).
        c_false_alarm: Cost of false alarm (default INR 12).

    Returns:
        Expected cost in INR per 1,000 orders.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = max(len(y), 1)
    pred = (p >= threshold).astype(np.int64)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    total_cost = fn * c_reactive + fp * c_false_alarm + tp * c_proactive
    return float(1000.0 * total_cost / n)


def optimize_cost_threshold(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    c_reactive: float = 95.0,
    c_proactive: float = 35.0,
    c_false_alarm: float = 12.0,
    fixed_tau: float | None = None,
) -> CostThresholdResult:
    """Evaluate ``Cost(tau)`` over ``[0.05, 0.95]`` with +-30% sensitivity (Section 5.7).

    When ``fixed_tau`` is provided (e.g. validation-selected ``tau*``), reported cost
    and savings are evaluated at ``fixed_tau`` without re-fitting on the test split.

    Args:
        y_true: Binary SLA breach labels.
        y_prob: Calibrated SLA breach probabilities.
        c_reactive: Reactive breach cost in INR (default 95).
        c_proactive: Proactive handling cost in INR (default 35).
        c_false_alarm: False alarm cost in INR (default 12).
        fixed_tau: Optional pre-selected operating threshold from validation split.

    Returns:
        ``CostThresholdResult`` with threshold, savings, sweep curve, and sensitivity table.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = max(len(y), 1)

    baseline_cost_1000 = float(1000.0 * (int(y.sum()) * c_reactive) / n)

    taus = np.round(np.arange(0.05, 0.955, 0.01), 2)
    rows: list[dict[str, float]] = []
    for tau in taus:
        t_val = float(tau)
        c_base = compute_cost_per_1000(y, p, t_val, c_reactive, c_proactive, c_false_alarm)
        c_low = compute_cost_per_1000(y, p, t_val, c_reactive * 0.7, c_proactive, c_false_alarm)
        c_high = compute_cost_per_1000(y, p, t_val, c_reactive * 1.3, c_proactive, c_false_alarm)
        rows.append(
            {
                "threshold": t_val,
                "cost_per_1000": round(c_base, 2),
                "cost_low_reactive_per_1000": round(c_low, 2),
                "cost_high_reactive_per_1000": round(c_high, 2),
            }
        )
    curve_df = pd.DataFrame(rows)
    if fixed_tau is not None:
        tau_star = round(float(fixed_tau), 2)
        best_cost = compute_cost_per_1000(y, p, tau_star, c_reactive, c_proactive, c_false_alarm)
    else:
        best_pos = int(np.asarray(curve_df["cost_per_1000"], dtype=np.float64).argmin())
        tau_star = float(np.asarray(curve_df["threshold"], dtype=np.float64)[best_pos])
        best_cost = float(np.asarray(curve_df["cost_per_1000"], dtype=np.float64)[best_pos])
    savings = max(0.0, baseline_cost_1000 - best_cost)
    savings_pct = round(100.0 * savings / max(baseline_cost_1000, 1e-6), 2)

    sensitivity: dict[str, dict[str, float]] = {}
    for label, mult in (("-30%", 0.7), ("base", 1.0), ("+30%", 1.3)):
        cr = c_reactive * mult
        base_c = float(1000.0 * (int(y.sum()) * cr) / n)
        if fixed_tau is not None:
            t_use = tau_star
            opt_c = compute_cost_per_1000(y, p, t_use, cr, c_proactive, c_false_alarm)
        else:
            c_vals = [
                compute_cost_per_1000(y, p, float(t), cr, c_proactive, c_false_alarm) for t in taus
            ]
            min_i = int(np.argmin(c_vals))
            t_use = float(taus[min_i])
            opt_c = float(c_vals[min_i])
        sav = max(0.0, base_c - opt_c)
        sensitivity[label] = {
            "c_reactive_inr": round(cr, 2),
            "tau_star": t_use,
            "baseline_cost_per_1000": round(base_c, 2),
            "optimal_cost_per_1000": round(opt_c, 2),
            "savings_per_1000": round(sav, 2),
            "savings_pct": round(100.0 * sav / max(base_c, 1e-6), 2),
        }

    return CostThresholdResult(
        tau_star=tau_star,
        cost_at_tau_per_1000=round(best_cost, 2),
        baseline_cost_per_1000=round(baseline_cost_1000, 2),
        savings_per_1000=round(savings, 2),
        savings_pct=savings_pct,
        curve=curve_df,
        sensitivity=sensitivity,
    )
