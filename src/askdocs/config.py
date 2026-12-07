from pathlib import Path

import yaml


def load_settings() -> dict:
    """Read config/settings.yaml from the repo root and return it as a dict."""
    path = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
