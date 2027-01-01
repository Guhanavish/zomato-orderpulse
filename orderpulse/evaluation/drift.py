"""Population Stability Index (PSI) feature drift monitor (Day 19 & Section 8.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from orderpulse.config import ROOT_DIR, get_settings
from orderpulse.core.logging import get_logger

logger = get_logger(__name__)

DRIFT_FEATURES: tuple[str, ...] = (
    "distance_km",
    "kitchen_load_30m",
    "zone_order_density_60m",
    "order_value_inr",
    "delay_min",
)


def compute_psi(
    expected: ArrayLike,
    actual: ArrayLike,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target distributions."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.maximum(exp_counts / max(len(exp), 1), eps)
    act_pct = np.maximum(act_counts / max(len(act), 1), eps)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def run_drift_report(
    df: pd.DataFrame,
    alert_threshold: float = 0.20,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compute PSI comparing train vs. test and non-festival vs. festival slices."""
    train_df = df.loc[df["split"] == "train"] if "split" in df.columns else df
    test_df = df.loc[df["split"] == "test"] if "split" in df.columns else df

    train_vs_test: dict[str, dict[str, Any]] = {}
    for col in DRIFT_FEATURES:
        if col in train_df.columns and col in test_df.columns:
            val = compute_psi(train_df[col].to_numpy(), test_df[col].to_numpy())
            train_vs_test[col] = {"psi": val, "alert": val > alert_threshold}

    festival_drift: dict[str, dict[str, Any]] = {}
    if "is_festival" in df.columns:
        non_fest = df.loc[~df["is_festival"].astype(bool)]
        fest = df.loc[df["is_festival"].astype(bool)]
        for col in DRIFT_FEATURES:
            if col in non_fest.columns and not fest.empty:
                val = compute_psi(non_fest[col].to_numpy(), fest[col].to_numpy())
                festival_drift[col] = {"psi": val, "alert": val > alert_threshold}

    report: dict[str, Any] = {
        "alert_threshold": alert_threshold,
        "train_vs_test": train_vs_test,
        "non_festival_vs_festival": festival_drift,
        "any_test_alert": any(v["alert"] for v in train_vs_test.values()),
        "any_festival_alert": any(v["alert"] for v in festival_drift.values()),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "PSI Drift check complete | test_alert=%s | festival_alert=%s",
        report["any_test_alert"],
        report["any_festival_alert"],
    )
    return report


def main() -> None:
    """CLI entrypoint for ``python -m orderpulse.evaluation.drift``."""
    settings = get_settings()
    feat_p = settings.processed_dir / "features.parquet"
    target = feat_p if feat_p.exists() else feat_p.with_suffix(".csv")
    df = pd.read_parquet(target) if target.suffix == ".parquet" else pd.read_csv(target)
    run_drift_report(df, out_path=ROOT_DIR / "reports" / "drift_report.json")


if __name__ == "__main__":
    main()
