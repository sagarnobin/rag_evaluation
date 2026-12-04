"""Load configuration: secrets from .env, everything else from config.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

# Ragas sends usage analytics by default; opt out before ragas is imported anywhere.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

REQUIRED_ENV = (
    "ENDPOINT_BASE_URL",
    "ENDPOINT_API_KEY",
    "LEHMUS_BASE_URL",
    "LEHMUS_API_KEY",
    "LEHMUS_JUDGE_MODEL",
    "LEHMUS_SMALL_MODEL",
    "LEHMUS_EMBED_MODEL",
)


@dataclass(frozen=True)
class Settings:
    env: dict[str, str]
    cfg: dict[str, Any]

    def path(self, rel: str) -> Path:
        return ROOT / rel

    # convenient accessors -------------------------------------------------
    @property
    def endpoint_base_url(self) -> str:
        return self.env["ENDPOINT_BASE_URL"].rstrip("/")

    @property
    def endpoint_api_key(self) -> str:
        return self.env["ENDPOINT_API_KEY"]

    @property
    def lehmus_base_url(self) -> str:
        return self.env["LEHMUS_BASE_URL"].rstrip("/")

    @property
    def lehmus_api_key(self) -> str:
        return self.env["LEHMUS_API_KEY"]

    @property
    def judge_model(self) -> str:
        return self.env["LEHMUS_JUDGE_MODEL"]

    @property
    def small_model(self) -> str:
        return self.env["LEHMUS_SMALL_MODEL"]

    @property
    def embed_model(self) -> str:
        return self.env["LEHMUS_EMBED_MODEL"]


@lru_cache(maxsize=1)
def get_settings(require_env: bool = True) -> Settings:
    load_dotenv(ROOT / ".env")
    env = {k: os.environ.get(k, "") for k in REQUIRED_ENV}
    missing = [k for k, v in env.items() if not v]
    if require_env and missing:
        raise RuntimeError(f"Missing variables in .env: {', '.join(missing)} (see .env.example)")
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return Settings(env=env, cfg=cfg)
