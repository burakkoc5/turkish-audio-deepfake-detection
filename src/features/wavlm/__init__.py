"""Frozen WavLM embeddings (Phase 5A). A subpackage, so the Phase 3 feature cache keeps its code hash."""
from .encoder import WavlmEncoder, code_hash, column_names, load_config, pool, weights_hash

__all__ = ["WavlmEncoder", "code_hash", "column_names", "load_config", "pool", "weights_hash"]
