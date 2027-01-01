"""Unit tests for OrderDataset, OrderPulseNet shapes, cold-start safety, and one-batch overfit."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from orderpulse.models.dataset import (
    EMBEDDING_BASE_COLS,
    OrderDataset,
    order_collate_fn,
)
from orderpulse.models.network import OrderPulseNet, OrderPulseNetConfig, embedding_dim_for
from orderpulse.models.trainer import seed_everything


def _dummy_vocab() -> dict[str, int]:
    return {col: 12 for col in EMBEDDING_BASE_COLS}


class TestOrderPulseNet(unittest.TestCase):
    """Verify network shapes, unknown-ID safety, ablations, and Gate-Check #3 one-batch overfit."""

    def test_embedding_dim_rule_and_forward_shapes(self) -> None:
        self.assertEqual(embedding_dim_for("restaurant_id", 1201), 24)
        self.assertEqual(embedding_dim_for("zone_id", 181), 12)
        self.assertEqual(embedding_dim_for("rider_id", 500), 16)
        self.assertEqual(embedding_dim_for("city", 20), 10)
        self.assertEqual(embedding_dim_for("other_large", 200), 50)

        cfg = OrderPulseNetConfig(vocab_sizes=_dummy_vocab())
        model = OrderPulseNet(cfg)
        batch_size = 16
        cat_ids = torch.randint(0, 12, (batch_size, len(EMBEDDING_BASE_COLS)))
        dense = torch.randn(batch_size, 32)
        text_emb = torch.randn(batch_size, 384)

        delay_pred, breach_logit = model(cat_ids, dense, text_emb)
        self.assertEqual(delay_pred.shape, (batch_size,))
        self.assertEqual(breach_logit.shape, (batch_size,))

    def test_cold_start_out_of_vocab_ids_map_safely_to_zero(self) -> None:
        cfg = OrderPulseNetConfig(vocab_sizes=_dummy_vocab())
        model = OrderPulseNet(cfg)
        model.eval()

        cat_unk = torch.zeros((4, len(EMBEDDING_BASE_COLS)), dtype=torch.long)
        cat_oov = torch.full((4, len(EMBEDDING_BASE_COLS)), 99999, dtype=torch.long)
        dense = torch.randn(4, 32)
        text = torch.randn(4, 384)

        with torch.no_grad():
            d_unk, b_unk = model(cat_unk, dense, text)
            d_oov, b_oov = model(cat_oov, dense, text)

        self.assertTrue(torch.allclose(d_unk, d_oov, atol=1e-6))
        self.assertTrue(torch.allclose(b_unk, b_oov, atol=1e-6))

    def test_ablation_modes_no_text_and_no_embeddings(self) -> None:
        cat_ids = torch.randint(0, 10, (8, len(EMBEDDING_BASE_COLS)))
        dense = torch.randn(8, 32)
        text = torch.randn(8, 384)

        m_no_text = OrderPulseNet(OrderPulseNetConfig(vocab_sizes=_dummy_vocab(), use_text=False))
        d1, b1 = m_no_text(cat_ids, dense, text)
        self.assertEqual(d1.shape, (8,))
        self.assertEqual(b1.shape, (8,))

        m_no_emb = OrderPulseNet(
            OrderPulseNetConfig(vocab_sizes=_dummy_vocab(), use_embeddings=False)
        )
        d2, b2 = m_no_emb(cat_ids, dense, text)
        self.assertEqual(d2.shape, (8,))
        self.assertEqual(b2.shape, (8,))

    def test_order_dataset_and_custom_collate_fn(self) -> None:
        n = 10
        ds = OrderDataset(
            cat_ids=np.zeros((n, len(EMBEDDING_BASE_COLS)), dtype=np.int64),
            dense=np.ones((n, 32), dtype=np.float32),
            text_emb=np.zeros((n, 384), dtype=np.float32),
            delay_min=np.arange(n, dtype=np.float32),
            sla_breach=(np.arange(n) > 5).astype(np.float32),
        )
        self.assertEqual(len(ds), n)
        batch = order_collate_fn([ds[0], ds[1], ds[2]])
        self.assertEqual(batch["dense"].shape, (3, 32))
        self.assertEqual(batch["delay_min"].shape, (3,))

    def test_one_batch_overfit_drives_loss_near_zero(self) -> None:
        """Gate-Check #3: verify model wiring by overfitting a single mini-batch near zero."""
        seed_everything(42)
        cfg = OrderPulseNetConfig(
            vocab_sizes=_dummy_vocab(),
            dropout_1=0.0,
            dropout_2=0.0,
        )
        model = OrderPulseNet(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        reg_loss_fn = nn.HuberLoss(delta=5.0)
        cls_loss_fn = nn.BCEWithLogitsLoss()

        bs = 16
        cat_ids = torch.randint(1, 10, (bs, len(EMBEDDING_BASE_COLS)))
        dense = torch.randn(bs, 32)
        text = torch.randn(bs, 384)
        y_reg = torch.linspace(-5.0, 20.0, bs)
        y_cls = (y_reg > 10.0).float()

        model.train()
        initial_loss = 0.0
        final_loss = 0.0
        for step in range(180):
            optimizer.zero_grad(set_to_none=True)
            p_reg, logit_cls = model(cat_ids, dense, text)
            loss = reg_loss_fn(p_reg, y_reg) + 5.0 * cls_loss_fn(logit_cls, y_cls)
            if step == 0:
                initial_loss = float(loss.item())
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        self.assertLess(final_loss, 0.15)
        self.assertLess(final_loss, initial_loss * 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
