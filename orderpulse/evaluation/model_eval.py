"""Week 2 slice evaluation and plotting utilities (learning, PR, reliability, Cost, slice error)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orderpulse.models.baselines import evaluate_predictions
from orderpulse.models.calibration import CostThresholdResult, ece, reliability_bins


def evaluate_by_slices(
    df: pd.DataFrame,
    delay_pred: ArrayLike,
    breach_prob: ArrayLike,
    threshold: float,
) -> pd.DataFrame:
    """Evaluate MAE, RMSE, PR-AUC, and F1 overall, per weather slice, and on festival days.

    Args:
        df: Held-out test DataFrame containing ``delay_min``, ``sla_breach``, ``weather``,
            and ``is_festival``.
        delay_pred: Predicted delay minutes aligned with ``df``.
        breach_prob: Calibrated breach probabilities aligned with ``df``.
        threshold: Cost-optimal decision threshold ``tau*``.

    Returns:
        DataFrame with one row per slice (Overall, Weather slices, Festival=True/False,
        and Stormy+Festival stress slice).
    """
    y_reg = df["delay_min"].to_numpy(dtype=np.float64)
    y_cls = df["sla_breach"].to_numpy(dtype=np.int64)
    p_reg = np.asarray(delay_pred, dtype=np.float64)
    p_cls = np.asarray(breach_prob, dtype=np.float64)

    rows: list[dict[str, str | int | float]] = []

    def _add(name: str, mask: NDArray[np.bool_]) -> None:
        count = int(mask.sum())
        if count == 0:
            return
        metrics = evaluate_predictions(
            y_reg[mask], p_reg[mask], y_cls[mask], p_cls[mask], threshold
        )
        rows.append({"slice": name, "n_orders": count, **metrics})

    _add("Overall", np.ones(len(df), dtype=bool))

    if "weather" in df.columns:
        weather_s = df["weather"].astype("string").fillna("unknown")
        for w in sorted(weather_s.unique().tolist()):
            _add(f"weather={w}", (weather_s == w).to_numpy(dtype=bool))

    if "is_festival" in df.columns:
        fest = df["is_festival"].astype(bool).to_numpy(dtype=bool)
        _add("festival=True", fest)
        _add("festival=False", ~fest)
        if "weather" in df.columns:
            stormy = (df["weather"].astype("string") == "Stormy").to_numpy(dtype=bool)
            _add("Stormy_or_Festival", stormy | fest)

    return pd.DataFrame(rows)


def plot_learning_curves(history: list[dict[str, float]], out_path: Path) -> Path:
    """Plot total, regression (Huber/MSE), and classification (WBCE) losses across epochs.

    Args:
        history: Epoch history list returned by ``Trainer.fit``.
        out_path: Destination PNG path.

    Returns:
        Path to saved PNG.
    """
    hist_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Total", color="#1f3a5f")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Total", color="#d62728")
    axes[0].set_title("Total Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["train_reg_loss"], label="Train Reg", color="#1f77b4")
    axes[1].plot(hist_df["epoch"], hist_df["val_reg_loss"], label="Val Reg", color="#ff7f0e")
    axes[1].set_title("Delay Regression Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(hist_df["epoch"], hist_df["train_cls_loss"], label="Train Cls", color="#2ca02c")
    axes[2].plot(hist_df["epoch"], hist_df["val_cls_loss"], label="Val Cls", color="#9467bd")
    axes[2].set_title("SLA-Breach Classification Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    tau_star: float,
    out_path: Path,
) -> Path:
    """Plot Precision-Recall curve with PR-AUC and operating point at ``tau*``.

    Args:
        y_true: Ground-truth binary breach labels.
        y_prob: Calibrated breach probabilities.
        tau_star: Cost-optimal decision threshold.
        out_path: Destination PNG path.

    Returns:
        Path to saved PNG.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    if len(np.unique(y)) > 1:
        precision, recall, thresholds = precision_recall_curve(y, p)
        pr_auc = float(average_precision_score(y, p))
        lbl = f"OrderPulseNet (PR-AUC={pr_auc:.3f})"
        ax.plot(recall, precision, color="#1f3a5f", linewidth=2.2, label=lbl)
        if len(thresholds) > 0:
            idx = int(np.argmin(np.abs(thresholds - tau_star)))
            ax.scatter(
                [recall[idx]],
                [precision[idx]],
                color="#d62728",
                s=70,
                zorder=5,
                label=f"Cost-optimal tau*={tau_star:.2f}",
            )
    ax.axhline(float(y.mean()), linestyle="--", color="grey", label=f"Base rate={y.mean():.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Held-Out Test Split)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_reliability_diagram(
    y_true: ArrayLike,
    prob_before: ArrayLike,
    prob_after: ArrayLike,
    temperature: float,
    out_path: Path,
) -> Path:
    """Plot calibration reliability diagram before and after temperature scaling (Section 5.5).

    Args:
        y_true: Ground-truth binary breach labels.
        prob_before: Uncalibrated probabilities ``sigmoid(z)``.
        prob_after: Calibrated probabilities ``sigmoid(z / T)``.
        temperature: Learned temperature scalar ``T``.
        out_path: Destination PNG path.

    Returns:
        Path to saved PNG.
    """
    bins_before = reliability_bins(y_true, prob_before).dropna()
    bins_after = reliability_bins(y_true, prob_after).dropna()
    ece_b = ece(y_true, prob_before)
    ece_a = ece(y_true, prob_after)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    if not bins_before.empty:
        ax.plot(
            bins_before["confidence"],
            bins_before["accuracy"],
            marker="o",
            color="#d62728",
            label=f"Before scaling (ECE={ece_b:.4f})",
        )
    if not bins_after.empty:
        ax.plot(
            bins_after["confidence"],
            bins_after["accuracy"],
            marker="s",
            color="#1f3a5f",
            label=f"After T={temperature:.2f} (ECE={ece_a:.4f})",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Breach Rate")
    ax.set_title("Reliability Diagram — Before vs. After Temperature Scaling")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cost_curve(cost_result: CostThresholdResult, out_path: Path) -> Path:
    """Plot ``Cost(tau)`` per 1,000 orders with ``tau*`` and +-30% reactive-cost sensitivity band.

    Args:
        cost_result: Output of ``optimize_cost_threshold``.
        out_path: Destination PNG path.

    Returns:
        Path to saved PNG.
    """
    curve = cost_result.curve
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(
        curve["threshold"],
        curve["cost_per_1000"],
        color="#1f3a5f",
        linewidth=2.2,
        label="Expected Cost(tau)",
    )
    ax.fill_between(
        curve["threshold"],
        curve["cost_low_reactive_per_1000"],
        curve["cost_high_reactive_per_1000"],
        color="#1f3a5f",
        alpha=0.15,
        label="C_reactive +/- 30% band",
    )
    ax.axhline(
        cost_result.baseline_cost_per_1000,
        linestyle="--",
        color="#d62728",
        label=f"Reactive Baseline (INR {cost_result.baseline_cost_per_1000:,.0f}/1k)",
    )
    ax.axvline(
        cost_result.tau_star,
        linestyle=":",
        color="#2ca02c",
        linewidth=2.0,
        label=f"tau*={cost_result.tau_star:.2f} (Saves INR {cost_result.savings_per_1000:,.0f}/1k)",
    )
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("Expected Net Cost (INR per 1,000 orders)")
    ax.set_title("Cost-Based Threshold Optimisation & Sensitivity Analysis")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_slice_errors(slice_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot MAE and RMSE across weather and festival slices.

    Args:
        slice_df: Output DataFrame from ``evaluate_by_slices``.
        out_path: Destination PNG path.

    Returns:
        Path to saved PNG.
    """
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(slice_df))
    width = 0.38
    ax.bar(x - width / 2, slice_df["mae"], width=width, label="MAE (min)", color="#1f3a5f")
    ax.bar(x + width / 2, slice_df["rmse"], width=width, label="RMSE (min)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(slice_df["slice"], rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Error (minutes)")
    ax.set_title("Held-Out Delay Error by Weather & Festival Slice")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
