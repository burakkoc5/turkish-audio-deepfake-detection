"""Shared loading for the SVM tools. Training and validation only; test clips are never read."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_common import read_csv  # noqa: E402

MANIFESTS, REPORTS = ROOT / "data" / "manifests", ROOT / "reports"
MODELS, PREDICTIONS = ROOT / "artifacts" / "models" / "svm", ROOT / "artifacts" / "predictions"
MATRIX = ROOT / "data" / "features" / "classical_matrix.npz"
MEMBER = {"A": lambda r: r["role"] != "alania_replacement", "B": lambda r: r["role"] != "mms"}
SUBSETS = {"common": ("real_core", "alania_core"), "own_A": ("real_core", "alania_core", "real_swap", "mms"),
           "own_B": ("real_core", "alania_core", "real_swap", "alania_replacement"), "mms": ("real_swap", "mms")}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows():
    """Feature manifest rows with role, label, speaker and text group from the sealed manifest."""
    master = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] != "test"}
    rows = []
    for r in read_csv(MANIFESTS / "features_full.csv"):
        m = master[r["source"], r["sample_id"]]
        rows.append({**r, "role": m["role"], "label": int(m["label"] == "synthetic"), "speaker": m["speaker"],
                     "text_group": m["text_group"], "master_split": m["split"], "pair_id": m["pair_id"]})
    return rows


def load_matrix():
    """All stored vectors in manifest order; written by `validate_svm.py data` after its checks."""
    with np.load(MATRIX) as data:
        if str(data["manifest"]) != file_hash(MANIFESTS / "features_full.csv"):
            raise SystemExit("the feature matrix is out of date; run validate_svm.py data")
        return data["vectors"]


def stored_names():
    return json.loads((MANIFESTS / "feature_names.json").read_text(encoding="utf-8"))


def pick(rows, split, dataset=None, subset=None):
    """Row indices of a training or validation part."""
    if split not in ("train", "validation"):
        raise ValueError("test clips are not used here")
    return np.array([i for i, r in enumerate(rows) if r["split"] == split and (dataset is None or MEMBER[dataset](r))
                     and (subset is None or r["role"] in SUBSETS[subset])])
