from pathlib import Path
from typing import Any

import yaml

from vigilis.utils.logger import logging

_PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


def load_yaml_config(filename: str) -> dict[str, Any]:
    """
    Load a YAML configuration file from the repository config/ directory.

    Args:
        filename (str): YAML filename under config/ (e.g., 'params.yml').

    Returns:
        dict[str, Any]: Parsed mapping, or an empty dict if missing or invalid.
    """
    config_filepath: Path = _PROJECT_ROOT / "config" / filename
    if not config_filepath.exists():
        return {}
    try:
        with open(config_filepath, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.warning(f"Failed to load config {config_filepath}: {e}")
        return {}


__all__ = ["load_yaml_config"]
