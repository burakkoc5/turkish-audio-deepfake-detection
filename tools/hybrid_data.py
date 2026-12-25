"""Shared loading for the hybrid-model tools: classical and WavLM features joined by sample ID."""
import csv

import numpy as np

from svm_data import MANIFESTS, ROOT, load_matrix, load_rows, pick, stored_names
from extract_wavlm import cache_folder, layer_hashes
from features import wavlm
from models.mlp import load_config

MODELS = ROOT / "artifacts" / "models" / "hybrid"
KEY = lambda r: (r["source"], r["sample_id"])


def names_of(inputs, layer):
    blocks = {"classical": stored_names(), "wavlm": wavlm.column_names(layer)}
    return [n for block in load_config()["inputs"][inputs] for n in blocks[block]]


class Features:
    """Looks every clip up by source and sample ID in both caches; row order is never assumed."""

    def __init__(self):
        self.config = wavlm.load_config()
        self.classical = {KEY(r): i for i, r in enumerate(load_rows())}
        self.vectors = load_matrix()  # Refuses a matrix made from another manifest.
        self.store = np.load(cache_folder(self.config) / "embeddings.npy", mmap_mode="r")
        self.embedded = {}
        with (MANIFESTS / "wavlm_embeddings.csv").open(encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                self.embedded.setdefault(KEY(r), {})[int(r["layer_number"])] = (int(r["row"]), r["output_hash"])

    def wavlm(self, rows, layer):
        k, found = self.config["layers"].index(layer), np.empty((len(rows), 1536), np.float32)
        for i, r in enumerate(rows):
            position, expected = self.embedded[KEY(r)][layer]
            found[i] = self.store[position, k]
            if layer_hashes(found[i:i + 1])[0] != expected:
                raise ValueError("a stored embedding differs from its hash")
        return found

    def matrix(self, rows, inputs, layer=None):
        blocks = {"classical": lambda: self.vectors[[self.classical[KEY(r)] for r in rows]], "wavlm": lambda: self.wavlm(rows, layer)}
        return np.hstack([blocks[b]().astype(np.float64) for b in load_config()["inputs"][inputs]])


def training_rows(rows, dataset):
    """Sorted by pair, so A and B differ only where MMS was replaced."""
    return sorted((rows[i] for i in pick(rows, "train", dataset)), key=lambda r: (r["pair_id"], r["label"]))


def common_rows(rows):
    found = [rows[i] for i in pick(rows, "validation", subset="common")]
    if any(r["source"] == "mms" for r in found):
        raise ValueError("MMS validation clips must not enter training or selection")
    return found


def labels_of(rows):
    return np.array([r["label"] for r in rows])
