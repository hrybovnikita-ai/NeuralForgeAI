import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / ".env"


class GoogleConfig:
    @classmethod
    def is_configured(cls) -> bool:
        value = os.environ.get("GOOGLE_API_KEY")
        if value is None:
            value = dotenv_values(ENV_PATH).get("GOOGLE_API_KEY")
        return bool((value or "").strip())

    @classmethod
    def api_key(cls) -> str:
        value = os.environ.get("GOOGLE_API_KEY")
        if value is None:
            value = dotenv_values(ENV_PATH).get("GOOGLE_API_KEY")
        key = (value or "").strip()
        if not key:
            raise ValueError("GOOGLE_API_KEY is missing; configure NeuralForgeAI/.env")
        return key
