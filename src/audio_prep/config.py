"""Versioned preprocessing parameters."""
import hashlib
import json
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "preprocessing.yaml"


def load_config(path=DEFAULT):
    """Return the settings, with a short hash of all values under `fingerprint`."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    text = json.dumps(config, sort_keys=True)
    config["fingerprint"] = hashlib.sha256(text.encode()).hexdigest()[:12]
    return config
