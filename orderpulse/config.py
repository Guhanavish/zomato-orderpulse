"""Application settings loaded from environment variables (Pydantic v2)."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Central configuration for the OrderPulse pipeline and services."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    random_seed: int = Field(default=42, ge=0)
    raw_orders_path: Path = Field(default=ROOT_DIR / "data" / "raw" / "orders_base.csv")
    processed_dir: Path = Field(default=ROOT_DIR / "data" / "processed")
    policies_dir: Path = Field(default=ROOT_DIR / "data" / "policies")
    artifacts_dir: Path = Field(default=ROOT_DIR / "artifacts")
    sla_breach_delay_min: int = Field(default=10, ge=0)
    llm_api_key: str = Field(default="")
    model_name: str = Field(default="gemini-2.5-flash")

    @classmethod
    def from_env(cls) -> Settings:
        """Instantiate settings from ``ORDERPULSE_*`` and standard env vars.

        Returns:
            Immutable ``Settings`` instance.
        """
        raw_path = os.getenv("ORDERPULSE_RAW_ORDERS_PATH")
        proc_dir = os.getenv("ORDERPULSE_PROCESSED_DIR")
        pol_dir = os.getenv("ORDERPULSE_POLICIES_DIR")
        art_dir = os.getenv("ORDERPULSE_ARTIFACTS_DIR")
        return cls(
            env=os.getenv("ORDERPULSE_ENV", "development"),
            log_level=os.getenv("ORDERPULSE_LOG_LEVEL", "INFO"),
            random_seed=int(os.getenv("ORDERPULSE_RANDOM_SEED", "42")),
            raw_orders_path=Path(raw_path)
            if raw_path
            else ROOT_DIR / "data" / "raw" / "orders_base.csv",
            processed_dir=Path(proc_dir) if proc_dir else ROOT_DIR / "data" / "processed",
            policies_dir=Path(pol_dir) if pol_dir else ROOT_DIR / "data" / "policies",
            artifacts_dir=Path(art_dir) if art_dir else ROOT_DIR / "artifacts",
            sla_breach_delay_min=int(os.getenv("ORDERPULSE_SLA_BREACH_MIN", "10")),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            model_name=os.getenv("MODEL_NAME", "gemini-2.5-flash"),
        )


def get_settings() -> Settings:
    """Return environment-backed application settings.

    Returns:
        Configured ``Settings`` object.
    """
    return Settings.from_env()
