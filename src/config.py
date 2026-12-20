"""Configuration utilities."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ilaas_api_key: str | None
    ilaas_base_url: str
    model_correction: str
    model_enrichissement: str


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        ilaas_api_key=os.getenv("ILAAS_API_KEY"),
        ilaas_base_url=os.getenv("ILAAS_BASE_URL", "https://llm.ilaas.fr/v1"),
        model_correction=os.getenv("MODEL_CORRECTION", "qwen-3.6-35b-instruct"),
        model_enrichissement=os.getenv("MODEL_ENRICHISSEMENT", "gemma-4-31b"),
    )
