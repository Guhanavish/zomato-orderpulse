"""PyTorch Trainer, EarlyStopping, Checkpointer, and TensorBoard logging (Section 5.3)."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from orderpulse.core.logging import get_logger
from orderpulse.models.calibration import sigmoid
from orderpulse.models.network import OrderPulseNet

logger = get_logger(__name__)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python random, NumPy, and PyTorch.

    Args:
        seed: Random seed integer.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainingConfig(BaseModel):
    """Hyperparameter configuration for ``Trainer``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lr: float = Field(default=3e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=256, ge=1)
    loss_type: Literal["huber", "mse"] = "huber"
    huber_delta: float = Field(default=5.0, gt=0.0)
    pos_weight: float = Field(default=4.0, gt=0.0)
    lambda_reg: float = Field(default=1.0, gt=0.0)
    lambda_cls: float = Field(default=5.0, gt=0.0)
    grad_clip_norm: float = Field(default=2.0, gt=0.0)
    patience: int = Field(default=5, ge=1)
    scheduler: Literal["onecycle", "plateau"] = "plateau"
    seed: int = Field(default=42, ge=0)
    device: str = "auto"
    tensorboard_dir: str | None = None


class EarlyStopping:
    """Stop training once validation loss fails to improve for ``patience`` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        """Initialize early stopping tracker.

        Args:
            patience: Number of consecutive non-improving epochs before stopping.
            min_delta: Minimum required decrease in validation loss to count as improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.bad_epochs: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Record latest validation loss and return True if training should stop.

        Args:
            val_loss: Scalar validation loss for the completed epoch.

        Returns:
            True if patience is exhausted, else False.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return self.should_stop


class Checkpointer:
    """Retains best model state_dict in memory and optionally writes best weights to disk."""

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        """Initialize checkpointer.

        Args:
            checkpoint_path: Optional ``.pt`` file path to save best model weights.
        """
        self.checkpoint_path = checkpoint_path
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def update(self, epoch: int, val_loss: float, model: nn.Module) -> bool:
        """Save model weights if ``val_loss`` improves over prior best.

        Args:
            epoch: 1-indexed epoch number.
            val_loss: Validation loss value.
            model: PyTorch module whose weights are snapshotted.

        Returns:
            True if a new best checkpoint was stored.
        """
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if self.checkpoint_path is not None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.best_state, self.checkpoint_path)
            return True
        return False

    def restore(self, model: nn.Module) -> None:
        """Load best stored weights back into ``model``."""
        if self.best_state is not None:
            model.load_state_dict(copy.deepcopy(self.best_state))


@dataclass(frozen=True)
class TrainingResult:
    """Outputs of a completed ``Trainer.fit`` run."""

    history: list[dict[str, float]]
    best_epoch: int
    best_val_loss: float


class Trainer:
    """Multi-task PyTorch trainer for ``OrderPulseNet`` (Huber/MSE + Weighted BCE)."""

    def __init__(
        self,
        model: OrderPulseNet,
        config: TrainingConfig,
        checkpoint_path: Path | None = None,
    ) -> None:
        """Initialize optimizer, loss functions, early stopping, and checkpointer.

        Args:
            model: ``OrderPulseNet`` instance to optimize.
            config: Validated ``TrainingConfig``.
            checkpoint_path: Optional file path for saving best checkpoint weights.
        """
        seed_everything(config.seed)
        self.config = config
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        if config.loss_type == "huber":
            self.reg_loss_fn: nn.Module = nn.HuberLoss(delta=config.huber_delta)
        else:
            self.reg_loss_fn = nn.MSELoss()

        pos_w = torch.tensor([config.pos_weight], dtype=torch.float32, device=self.device)
        self.cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        self.early_stopping = EarlyStopping(patience=config.patience)
        self.checkpointer = Checkpointer(checkpoint_path=checkpoint_path)

    def _compute_batch_losses(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total, regression, and classification losses for one mini-batch."""
        cat_ids = batch["cat_ids"].to(self.device)
        dense = batch["dense"].to(self.device)
        text_emb = batch["text_emb"].to(self.device)
        y_reg = batch["delay_min"].to(self.device)
        y_cls = batch["sla_breach"].to(self.device)

        pred_reg, logit_cls = self.model(cat_ids, dense, text_emb)
        loss_reg: torch.Tensor = self.reg_loss_fn(pred_reg, y_reg)
        loss_cls: torch.Tensor = self.cls_loss_fn(logit_cls, y_cls)
        total = self.config.lambda_reg * loss_reg + self.config.lambda_cls * loss_cls
        return total, loss_reg, loss_cls

    def _make_tb_writer(self) -> Any:
        """Create optional TensorBoard SummaryWriter when configured and installed."""
        if not self.config.tensorboard_dir:
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore[attr-defined]

            return SummaryWriter(log_dir=self.config.tensorboard_dir)  # type: ignore[no-untyped-call]
        except Exception:
            return None

    def fit(
        self,
        train_loader: DataLoader[dict[str, torch.Tensor]],
        val_loader: DataLoader[dict[str, torch.Tensor]],
    ) -> TrainingResult:
        """Train ``OrderPulseNet`` with LR scheduling, grad clipping, and early stopping.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.

        Returns:
            ``TrainingResult`` with per-epoch loss/metric history and best checkpoint info.
        """
        scheduler: Any
        if self.config.scheduler == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.lr,
                epochs=self.config.epochs,
                steps_per_epoch=max(1, len(train_loader)),
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=2
            )

        writer = self._make_tb_writer()
        history: list[dict[str, float]] = []

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            tr_tot, tr_reg, tr_cls, tr_n = 0.0, 0.0, 0.0, 0

            for batch in train_loader:
                self.optimizer.zero_grad(set_to_none=True)
                total, loss_reg, loss_cls = self._compute_batch_losses(batch)
                total.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.grad_clip_norm
                )
                self.optimizer.step()
                if self.config.scheduler == "onecycle":
                    scheduler.step()

                bs = int(batch["delay_min"].shape[0])
                tr_tot += float(total.item()) * bs
                tr_reg += float(loss_reg.item()) * bs
                tr_cls += float(loss_cls.item()) * bs
                tr_n += bs

            # Validation pass
            self.model.eval()
            va_tot, va_reg, va_cls, va_n = 0.0, 0.0, 0.0, 0
            va_reg_preds: list[NDArray[np.float64]] = []
            va_reg_trues: list[NDArray[np.float64]] = []
            va_cls_logits: list[NDArray[np.float64]] = []
            va_cls_trues: list[NDArray[np.float64]] = []

            with torch.no_grad():
                for batch in val_loader:
                    total, loss_reg, loss_cls = self._compute_batch_losses(batch)
                    cat_ids = batch["cat_ids"].to(self.device)
                    dense = batch["dense"].to(self.device)
                    text_emb = batch["text_emb"].to(self.device)
                    pred_reg, logit_cls = self.model(cat_ids, dense, text_emb)

                    bs = int(batch["delay_min"].shape[0])
                    va_tot += float(total.item()) * bs
                    va_reg += float(loss_reg.item()) * bs
                    va_cls += float(loss_cls.item()) * bs
                    va_n += bs

                    va_reg_preds.append(pred_reg.cpu().numpy().astype(np.float64))
                    va_reg_trues.append(batch["delay_min"].numpy().astype(np.float64))
                    va_cls_logits.append(logit_cls.cpu().numpy().astype(np.float64))
                    va_cls_trues.append(batch["sla_breach"].numpy().astype(np.float64))

            tr_loss = tr_tot / max(tr_n, 1)
            tr_reg_loss = tr_reg / max(tr_n, 1)
            tr_cls_loss = tr_cls / max(tr_n, 1)
            va_loss = va_tot / max(va_n, 1)
            va_reg_loss = va_reg / max(va_n, 1)
            va_cls_loss = va_cls / max(va_n, 1)

            y_reg_all = np.concatenate(va_reg_trues)
            p_reg_all = np.concatenate(va_reg_preds)
            y_cls_all = np.concatenate(va_cls_trues)
            z_cls_all = np.concatenate(va_cls_logits)

            val_mae = float(np.mean(np.abs(y_reg_all - p_reg_all)))
            val_pr_auc = (
                float(average_precision_score(y_cls_all, sigmoid(z_cls_all)))
                if len(np.unique(y_cls_all)) > 1
                else 0.0
            )

            if self.config.scheduler == "plateau":
                scheduler.step(va_loss)

            record = {
                "epoch": float(epoch),
                "train_loss": round(tr_loss, 5),
                "train_reg_loss": round(tr_reg_loss, 5),
                "train_cls_loss": round(tr_cls_loss, 5),
                "val_loss": round(va_loss, 5),
                "val_reg_loss": round(va_reg_loss, 5),
                "val_cls_loss": round(va_cls_loss, 5),
                "val_mae": round(val_mae, 4),
                "val_pr_auc": round(val_pr_auc, 4),
            }
            history.append(record)

            if writer is not None:
                writer.add_scalar("loss/train_total", tr_loss, epoch)
                writer.add_scalar("loss/train_reg", tr_reg_loss, epoch)
                writer.add_scalar("loss/train_cls", tr_cls_loss, epoch)
                writer.add_scalar("loss/val_total", va_loss, epoch)
                writer.add_scalar("loss/val_reg", va_reg_loss, epoch)
                writer.add_scalar("loss/val_cls", va_cls_loss, epoch)
                writer.add_scalar("metrics/val_mae", val_mae, epoch)
                writer.add_scalar("metrics/val_pr_auc", val_pr_auc, epoch)

            self.checkpointer.update(epoch, va_loss, self.model)
            if self.early_stopping.step(va_loss):
                logger.info(
                    "Early stopping at epoch %d (best epoch=%d, val_loss=%.4f)",
                    epoch,
                    self.checkpointer.best_epoch,
                    self.checkpointer.best_loss,
                )
                break

        if writer is not None:
            writer.close()

        self.checkpointer.restore(self.model)
        return TrainingResult(
            history=history,
            best_epoch=self.checkpointer.best_epoch,
            best_val_loss=round(self.checkpointer.best_loss, 5),
        )

    def predict(
        self, loader: DataLoader[dict[str, torch.Tensor]]
    ) -> dict[str, NDArray[np.float64]]:
        """Run inference over a DataLoader returning predictions and ground-truth arrays.

        Args:
            loader: Evaluation DataLoader.

        Returns:
            Dictionary with ``delay_pred``, ``breach_logit``, ``delay_true``, ``breach_true``.
        """
        self.model.eval()
        reg_preds: list[NDArray[np.float64]] = []
        cls_logits: list[NDArray[np.float64]] = []
        reg_trues: list[NDArray[np.float64]] = []
        cls_trues: list[NDArray[np.float64]] = []

        with torch.no_grad():
            for batch in loader:
                cat_ids = batch["cat_ids"].to(self.device)
                dense = batch["dense"].to(self.device)
                text_emb = batch["text_emb"].to(self.device)
                pred_reg, logit_cls = self.model(cat_ids, dense, text_emb)

                reg_preds.append(pred_reg.cpu().numpy().astype(np.float64))
                cls_logits.append(logit_cls.cpu().numpy().astype(np.float64))
                reg_trues.append(batch["delay_min"].numpy().astype(np.float64))
                cls_trues.append(batch["sla_breach"].numpy().astype(np.float64))

        return {
            "delay_pred": np.concatenate(reg_preds),
            "breach_logit": np.concatenate(cls_logits),
            "delay_true": np.concatenate(reg_trues),
            "breach_true": np.concatenate(cls_trues),
        }
