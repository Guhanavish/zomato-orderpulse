"""Integration-style fast unit test for the Week 2 training, evaluation, and reporting flow."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from orderpulse.features.pipeline import generate_synthetic_orders_base, run_feature_pipeline
from orderpulse.models.train import ExperimentSpec, run_week2_training


class TestWeek2TrainingPipeline(unittest.TestCase):
    """Verify end-to-end training, registry promotion, figures, and week2.md generation."""

    def test_fast_week2_training_produces_all_deliverables(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=450, seed=42)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            proc_dir = tmp / "processed"
            art_dir = tmp / "artifacts"
            rep_dir = tmp / "reports"
            run_feature_pipeline(processed_dir=proc_dir, seed=42, raw_df_override=raw)

            fast_specs = (
                ExperimentSpec("net_mse", loss_type="mse"),
                ExperimentSpec("net_huber_d5", loss_type="huber", huber_delta=5.0),
                ExperimentSpec("net_ablation_no_text", loss_type="huber", use_text=False),
            )
            summary = run_week2_training(
                features_path=proc_dir / "features.parquet",
                artifacts_dir=art_dir,
                reports_dir=rep_dir,
                epochs=2,
                batch_size=64,
                seed=42,
                use_sentence_transformers=False,
                experiment_specs=fast_specs,
                version="v1",
            )

            self.assertEqual(summary["promoted_version"], "v1")
            self.assertEqual(summary["n_experiments"], 5)  # 2 baselines + 3 neural specs
            self.assertTrue((art_dir / "models" / "v1" / "model.pt").exists())
            self.assertTrue((art_dir / "models" / "promoted.json").exists())
            self.assertTrue((rep_dir / "week2.md").exists())
            self.assertTrue((rep_dir / "week2_experiments.csv").exists())
            for fig_name in (
                "learning_curves.png",
                "pr_curve.png",
                "reliability_diagram.png",
                "cost_threshold_curve.png",
                "slice_errors.png",
            ):
                fig_path = rep_dir / "figures" / fig_name
                self.assertTrue(fig_path.exists() and fig_path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
