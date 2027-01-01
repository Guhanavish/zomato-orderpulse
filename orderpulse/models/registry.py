"""Versioned ModelRegistry for saving, loading, and promoting OrderPulseNet (Section 6.1)."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from orderpulse.core.logging import get_logger
from orderpulse.models.calibration import TemperatureScaler
from orderpulse.models.network import OrderPulseNet, OrderPulseNetConfig

logger = get_logger(__name__)


@dataclass(frozen=True)
class LoadedModelBundle:
    """All restored artifacts for a versioned ``OrderPulseNet`` release."""

    version: str
    model: OrderPulseNet
    config: OrderPulseNetConfig
    metrics: dict[str, Any]
    calibration: TemperatureScaler
    encoders: dict[str, Any]


class ModelRegistry:
    """Filesystem model registry under ``artifacts/models/v{n}/`` (Section 3.2 & Week 2)."""

    def __init__(self, models_dir: str | Path) -> None:
        """Initialize registry rooted at ``models_dir``.

        Args:
            models_dir: Directory storing ``v1``, ``v2``, ... model subdirectories.
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.promoted_file = self.models_dir / "promoted.json"

    def save(
        self,
        version: str,
        model: OrderPulseNet,
        config: OrderPulseNetConfig,
        metrics: dict[str, Any],
        calibration: TemperatureScaler,
        encoders: dict[str, Any],
    ) -> Path:
        """Save model weights, config, metrics, calibration, and encoders for a version.

        Args:
            version: Version tag such as ``v1``.
            model: Trained ``OrderPulseNet`` instance.
            config: Validated ``OrderPulseNetConfig``.
            metrics: Offline evaluation metrics dictionary.
            calibration: Fitted ``TemperatureScaler``.
            encoders: Preprocessing scalers/vocabularies bundle.

        Returns:
            Path to the created version directory.
        """
        version_dir = self.models_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), version_dir / "model.pt")
        (version_dir / "config.json").write_text(
            config.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (version_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
        )
        calibration.save(version_dir / "calibration.json")
        with (version_dir / "encoders.pkl").open("wb") as fh:
            pickle.dump(encoders, fh, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info("Saved model version '%s' to %s", version, version_dir)
        return version_dir

    def load(self, version: str | None = None, device: str = "cpu") -> LoadedModelBundle:
        """Load a saved model version (defaults to promoted version if ``version`` is None).

        Args:
            version: Specific version tag (e.g. ``v1``) or ``None`` to load promoted release.
            device: Target PyTorch device string (default ``cpu``).

        Returns:
            ``LoadedModelBundle`` with model in ``.eval()`` mode.

        Raises:
            FileNotFoundError: If requested version or required artifacts do not exist.
        """
        target_version = version or self.get_promoted_version()
        version_dir = self.models_dir / target_version
        if not version_dir.exists():
            msg = f"Model version '{target_version}' not found in {self.models_dir}"
            raise FileNotFoundError(msg)

        config = OrderPulseNetConfig.model_validate_json(
            (version_dir / "config.json").read_text(encoding="utf-8")
        )
        model = OrderPulseNet(config)
        state = torch.load(version_dir / "model.pt", map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        metrics: dict[str, Any] = json.loads(
            (version_dir / "metrics.json").read_text(encoding="utf-8")
        )
        calibration = TemperatureScaler.load(version_dir / "calibration.json")
        with (version_dir / "encoders.pkl").open("rb") as fh:
            encoders: dict[str, Any] = pickle.load(fh)

        return LoadedModelBundle(
            version=target_version,
            model=model,
            config=config,
            metrics=metrics,
            calibration=calibration,
            encoders=encoders,
        )

    def promote(self, version: str) -> Path:
        """Mark a saved version as the active production model in ``promoted.json``.

        Args:
            version: Saved version tag to promote.

        Returns:
            Path to ``promoted.json``.

        Raises:
            FileNotFoundError: If ``version`` has not been saved yet.
        """
        version_dir = self.models_dir / version
        required = ("model.pt", "config.json", "metrics.json", "calibration.json", "encoders.pkl")
        missing = [f for f in required if not (version_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Cannot promote '{version}'; missing artifacts: {', '.join(missing)}"
            )

        metrics = json.loads((version_dir / "metrics.json").read_text(encoding="utf-8"))
        payload = {
            "promoted_version": version,
            "promoted_at": datetime.now(UTC).isoformat(),
            "metrics_summary": metrics,
        }
        self.promoted_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Promoted model version '%s' as active production release", version)
        return self.promoted_file

    def get_promoted_version(self) -> str:
        """Return currently promoted version name.

        Raises:
            FileNotFoundError: If no model version has been promoted yet.
        """
        if not self.promoted_file.exists():
            raise FileNotFoundError(f"No promoted model found at {self.promoted_file}")
        data = json.loads(self.promoted_file.read_text(encoding="utf-8"))
        return str(data["promoted_version"])

    def list_versions(self) -> list[str]:
        """List all saved version directories in sorted order."""
        return sorted(
            p.name for p in self.models_dir.iterdir() if p.is_dir() and (p / "model.pt").exists()
        )
