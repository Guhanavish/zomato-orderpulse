"""Unit tests for TemperatureScaler, ECE, Cost(tau) optimisation, and ModelRegistry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from orderpulse.models.calibration import (
    TemperatureScaler,
    ece,
    optimize_cost_threshold,
    sigmoid,
)
from orderpulse.models.dataset import EMBEDDING_BASE_COLS
from orderpulse.models.network import OrderPulseNet, OrderPulseNetConfig
from orderpulse.models.registry import ModelRegistry


class TestCalibrationAndRegistry(unittest.TestCase):
    """Verify calibration math, cost-based threshold sensitivity, and artifact persistence."""

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        rng = np.random.default_rng(42)
        true_logits = rng.normal(0.0, 1.4, size=2000)
        true_probs = sigmoid(true_logits)
        y_true = (rng.random(2000) < true_probs).astype(np.int64)

        # Simulate weighted-BCE overconfidence (logits scaled up 3x)
        overconfident_logits = true_logits * 3.0
        scaler = TemperatureScaler().fit(overconfident_logits, y_true)

        self.assertGreater(scaler.temperature, 1.8)
        self.assertLess(scaler.ece_after, scaler.ece_before)
        self.assertLess(scaler.ece_after, 0.05)
        self.assertLess(scaler.nll_after, scaler.nll_before)

    def test_ece_zero_for_perfect_predictions(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(ece(y, p), 0.0, places=6)

    def test_cost_threshold_optimisation_beats_reactive_baseline(self) -> None:
        rng = np.random.default_rng(42)
        y = np.array([0] * 800 + [1] * 200, dtype=np.int64)
        p = np.concatenate([rng.uniform(0.01, 0.25, 800), rng.uniform(0.55, 0.98, 200)])

        res = optimize_cost_threshold(y, p, c_reactive=95.0, c_proactive=35.0, c_false_alarm=12.0)
        self.assertGreater(res.savings_per_1000, 0.0)
        self.assertGreater(res.savings_pct, 20.0)
        self.assertIn("-30%", res.sensitivity)
        self.assertIn("+30%", res.sensitivity)
        self.assertGreaterEqual(res.tau_star, 0.05)
        self.assertLessEqual(res.tau_star, 0.95)

    def test_model_registry_save_promote_and_load_roundtrip(self) -> None:
        vocab = {col: 8 for col in EMBEDDING_BASE_COLS}
        cfg = OrderPulseNetConfig(vocab_sizes=vocab)
        model = OrderPulseNet(cfg)
        model.eval()
        scaler = TemperatureScaler(temperature=1.75)

        with tempfile.TemporaryDirectory() as tmp_dir:
            reg = ModelRegistry(Path(tmp_dir) / "models")
            v_dir = reg.save(
                version="v1",
                model=model,
                config=cfg,
                metrics={"mae": 3.4, "pr_auc": 0.78},
                calibration=scaler,
                encoders={"vocab_sizes": vocab},
            )
            expected = (
                "model.pt",
                "config.json",
                "metrics.json",
                "calibration.json",
                "encoders.pkl",
            )
            for fname in expected:
                self.assertTrue((v_dir / fname).exists())

            reg.promote("v1")
            self.assertEqual(reg.get_promoted_version(), "v1")
            self.assertEqual(reg.list_versions(), ["v1"])

            loaded = reg.load()
            self.assertEqual(loaded.version, "v1")
            self.assertAlmostEqual(loaded.calibration.temperature, 1.75, places=4)

            cat_ids = torch.zeros((2, len(EMBEDDING_BASE_COLS)), dtype=torch.long)
            dense = torch.randn(2, 32)
            text = torch.randn(2, 384)
            with torch.no_grad():
                d1, b1 = model(cat_ids, dense, text)
                d2, b2 = loaded.model(cat_ids, dense, text)
            self.assertTrue(torch.allclose(d1, d2, atol=1e-6))
            self.assertTrue(torch.allclose(b1, b2, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
