"""Settings, seeds and technical quality rules shared by the XTTS tools.

Only standard packages are imported here, so both environments can use this module.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from data_common import measure, normalize_text

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "xtts_generation.yaml"
MODEL_DIR = ROOT / "artifacts" / "models" / "xtts-v2"
MANIFESTS = ROOT / "data" / "manifests"
PLAN = MANIFESTS / "xtts_test_plan.csv"
PILOT = ROOT / "data" / "pilot" / "xtts"
RAW = ROOT / "data" / "raw" / "xtts"
MANIFEST = MANIFESTS / "xtts_generated.csv"
REPORTS = ROOT / "reports"
ALANIA = ROOT / "data" / "raw" / "alania"


def load_config():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    fixed = {k: config[k] for k in ("version", "generation", "seed_rule", "retry", "quality")}
    fixed["model"] = [config["model"][k] for k in ("repository", "revision")]
    fixed["threads"] = config["runtime"]["threads"]  # The output samples depend on it.
    config["generation_config_hash"] = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    return config


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def samples_hash(samples):
    """Hash of the samples only; a float WAV header holds a time stamp."""
    return hashlib.sha256(np.asarray(samples, dtype=np.float32).tobytes()).hexdigest()


def seed_of(config, sample_id, attempt):
    text = "|".join((config["model"]["repository"], config["model"]["revision"], sample_id, str(attempt)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def quality(path, text, rules, codes=None, code_limit=None):
    """Return (measurements, reasons). Passing does not mean that the words are right."""
    try:
        m = measure(path)
    except Exception as error:
        return {}, f"unreadable_or_silent:{type(error).__name__}"
    samples = np.abs(sf.read(str(path), dtype="float32")[0])
    m["samples_at_full_scale"] = int((samples >= rules["full_scale"]).sum())
    m["silence_ratio"] = round(1 - m["active_speech_s_40db"] / m["measured_duration_s"], 4)
    m["chars_per_active_second"] = round(len(normalize_text(text)) / max(m["active_speech_s_40db"], 0.01), 2)
    low, high = rules["chars_per_active_second"]
    reasons = [name for name, bad in (
        ("too_short", m["measured_duration_s"] < rules["min_seconds"]),
        ("near_silent", m["rms_dbfs"] < rules["min_rms_dbfs"]),
        ("clipping", m["samples_at_full_scale"] > 0),
        ("too_fast_missing_words", m["chars_per_active_second"] > high),
        ("too_slow_repeats", m["chars_per_active_second"] < low),
        ("long_edge_silence", max(m["leading_silence_s_40db"], m["trailing_silence_s_40db"]) > rules["max_edge_silence_seconds"]),
        ("mostly_silent", m["silence_ratio"] > rules["max_silence_ratio"]),
        ("token_limit_truncation", codes is not None and codes >= code_limit),
    ) if bad]
    return m, ";".join(reasons)


def with_retries(config, sample_id, attempt_once):
    """Run attempt_once(attempt, seed) -> record until one passes. Every attempt is returned."""
    records = []
    for attempt in range(config["retry"]["max_attempts"]):
        record = attempt_once(attempt, seed_of(config, sample_id, attempt))
        records.append(record)
        if record["qc_status"] == "pass":
            break
    return records
