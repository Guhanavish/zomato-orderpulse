"""Validation-only hyperparameter tuning for OrderPulseNet (never touches test split)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader

from orderpulse.config import ROOT_DIR, get_settings
from orderpulse.core.logging import get_logger
from orderpulse.models.calibration import TemperatureScaler, optimize_cost_threshold
from orderpulse.models.dataset import (
    DensePreprocessor,
    OrderDataset,
    build_dataloaders,
    compute_kitchen_note_embeddings,
    extract_cat_indices,
    infer_vocab_sizes,
    order_collate_fn,
)
from orderpulse.models.network import OrderPulseNet, OrderPulseNetConfig
from orderpulse.models.trainer import Trainer, TrainingConfig, seed_everything

logger = get_logger(__name__)

CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "name": "tune_skip_reg10_cls5_onecycle",
        "lr": 5e-3,
        "weight_decay": 1e-4,
        "epochs": 50,
        "batch_size": 128,
        "scheduler": "onecycle",
        "dropout_1": 0.0,
        "dropout_2": 0.0,
        "lambda_reg": 10.0,
        "lambda_cls": 5.0,
        "loss_type": "mse",
    },
    {
        "name": "tune_skip_small_onecycle",
        "lr": 5e-3,
        "weight_decay": 1e-4,
        "epochs": 50,
        "batch_size": 128,
        "scheduler": "onecycle",
        "dropout_1": 0.05,
        "dropout_2": 0.0,
        "hidden_dim_1": 128,
        "hidden_dim_2": 64,
        "lambda_reg": 6.0,
        "lambda_cls": 8.0,
        "loss_type": "mse",
    },
    {
        "name": "tune_skip_huber8_reg10",
        "lr": 4e-3,
        "weight_decay": 1e-4,
        "epochs": 50,
        "batch_size": 128,
        "scheduler": "onecycle",
        "dropout_1": 0.05,
        "dropout_2": 0.0,
        "lambda_reg": 10.0,
        "lambda_cls": 8.0,
        "loss_type": "huber",
        "huber_delta": 8.0,
    },
)


def main() -> None:
    """Run validation-only candidates and write results to reports/tuning_validation.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    settings = get_settings()
    feat_path = settings.processed_dir / "features.parquet"
    df = pd.read_parquet(feat_path)
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    assert set(train_df["split"].astype(str)) == {"train"}
    assert set(val_df["split"].astype(str)) == {"val"}

    preproc = DensePreprocessor().fit(train_df)
    vocab_sizes = infer_vocab_sizes(df)
    emb_cache = settings.processed_dir / "kitchen_embeddings.parquet"

    tr_text = compute_kitchen_note_embeddings(
        train_df["kitchen_note"], cache_path=emb_cache, use_sentence_transformers=True
    )
    va_text = compute_kitchen_note_embeddings(
        val_df["kitchen_note"], cache_path=emb_cache, use_sentence_transformers=True
    )

    tr_ds = OrderDataset(
        cat_ids=extract_cat_indices(train_df),
        dense=preproc.transform(train_df),
        text_emb=tr_text,
        delay_min=train_df["delay_min"].to_numpy(dtype=np.float32),
        sla_breach=train_df["sla_breach"].to_numpy(dtype=np.float32),
    )
    va_ds = OrderDataset(
        cat_ids=extract_cat_indices(val_df),
        dense=preproc.transform(val_df),
        text_emb=va_text,
        delay_min=val_df["delay_min"].to_numpy(dtype=np.float32),
        sla_breach=val_df["sla_breach"].to_numpy(dtype=np.float32),
    )

    auto_pos_weight = float((train_df["sla_breach"] == 0).sum() / max(
        int((train_df["sla_breach"] == 1).sum()), 1
    ))
    results: list[dict[str, Any]] = []
    for cand in CANDIDATES:
        seed_everything(args.seed)
        net_cfg = OrderPulseNetConfig(
            vocab_sizes=vocab_sizes,
            dense_dim=len(preproc.feature_names),
            text_dim=tr_text.shape[1],
            dropout_1=float(cand["dropout_1"]),
            dropout_2=float(cand["dropout_2"]),
            hidden_dim_1=int(cand.get("hidden_dim_1", 256)),
            hidden_dim_2=int(cand.get("hidden_dim_2", 128)),
        )
        tr_cfg = TrainingConfig(
            lr=float(cand["lr"]),
            weight_decay=float(cand["weight_decay"]),
            epochs=int(cand["epochs"]),
            batch_size=int(cand["batch_size"]),
            scheduler=str(cand["scheduler"]),  # type: ignore[arg-type]
            loss_type=str(cand["loss_type"]),  # type: ignore[arg-type]
            huber_delta=float(cand.get("huber_delta", 5.0)),
            lambda_reg=float(cand["lambda_reg"]),
            lambda_cls=float(cand["lambda_cls"]),
            pos_weight=min(50.0, max(0.5, auto_pos_weight)),
            patience=int(cand.get("patience", 5)),
            seed=args.seed,
        )
        model = OrderPulseNet(net_cfg)
        loaders = build_dataloaders(
            tr_ds,
            va_ds,
            va_ds,
            batch_size=int(cand["batch_size"]),
            pin_memory=torch.cuda.is_available(),
        )
        trainer = Trainer(model=model, config=tr_cfg)
        train_res = trainer.fit(loaders["train"], loaders["val"])
        va_pred = trainer.predict(loaders["val"])

        delay_true = np.asarray(va_pred["delay_true"], dtype=np.float64)
        delay_pred = np.asarray(va_pred["delay_pred"], dtype=np.float64)
        breach_true = np.asarray(va_pred["breach_true"], dtype=np.int64)
        breach_logits = np.asarray(va_pred["breach_logit"], dtype=np.float64)
        scaler = TemperatureScaler().fit(
            breach_logits, breach_true, pos_weight=tr_cfg.pos_weight
        )
        probs = scaler.predict_proba(breach_logits)
        tau = optimize_cost_threshold(breach_true, probs).tau_star
        f1 = float(f1_score(breach_true, (probs >= tau).astype(int)))
        pr_auc = float(average_precision_score(breach_true, probs))
        mae = float(np.mean(np.abs(delay_true - delay_pred)))
        rmse = float(np.sqrt(np.mean((delay_true - delay_pred) ** 2)))
        row: dict[str, Any] = {
            "name": cand["name"],
            "val_mae": round(mae, 4),
            "val_rmse": round(rmse, 4),
            "val_pr_auc": round(pr_auc, 4),
            "val_f1_at_tau": round(f1, 4),
            "val_tau": tau,
            "best_epoch": train_res.best_epoch,
            "config": cand,
        }
        results.append(row)
        logger.info("TUNE %s -> %s", cand["name"], json.dumps(row))
        print("TUNE", json.dumps(row), flush=True)

    out_dir = ROOT_DIR / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuning_validation.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    best = min(results, key=lambda r: r["val_mae"] - 0.3 * r["val_pr_auc"])
    print("BEST_VAL", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
