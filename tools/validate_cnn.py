"""Integrity checks around the CNN.

    data      cached log-Mel files, sizes and batch composition of the training plan
    models    after training: metadata, reload, thresholds, statistics, single-file inference
"""
import argparse
import json

import numpy as np

from svm_data import MANIFESTS, REPORTS, load_rows, pick
from data_common import read_csv
from evaluate_cnn import SCORES
from models import cnn
from models.inference import classify_file
from models.metrics import equal_error_threshold
from preprocess_dataset import codec_input
from train_cnn import HISTORY, MODELS, batches, load_log_mels, loss_of, state_hash, training_order
from validate_svm import report


def data():
    """Split, cache and separation checks run in `validate_svm.py data`; these cover the CNN input."""
    rows, config = load_rows(), cnn.load_config()
    matrices = load_log_mels(rows)  # Raises if a file differs from its hash.
    t, checks = config["training"], []
    checks.append(("Log-Mel matrices with a wrong shape, type or value", sum(m.shape != (int(r["frames"]), 80) or m.dtype != np.float32 or not np.isfinite(m).all() for m, r in zip(matrices, rows))))
    checks.append(("Test clips loaded", sum(r["split"] == "test" for r in rows)))
    for d in "AB":
        some = training_order(rows, d)
        labels, lengths = np.array([r["label"] for r in some]), np.array([int(r["frames"]) for r in some])
        plan = batches(lengths, t["batch_size"], t["bucket_batches"], config["primary_seed"], 1)
        share, padding = np.array([labels[b].mean() for b in plan]), {y: np.concatenate([(lengths[b].max() - lengths[b])[labels[b] == y] for b in plan]) for y in (0, 1)}
        checks.append((f"Training clips of {d} not used exactly once per epoch", int(sorted(np.concatenate(plan)) != list(range(8000)))))
        checks.append((f"Batches of {d} with one class only", int(((share == 0) | (share == 1)).sum())))
        print(f"{d}: synthetic share per batch {share.min():.2f}-{share.max():.2f}, mean padding human {padding[0].mean():.1f}, synthetic {padding[1].mean():.1f} frames")
    position = lambda d: [(r["pair_id"], r["label"]) for r in training_order(rows, d)]
    checks.append(("Training order of A and B not aligned by pair", int(position("A") != position("B"))))
    report(checks, "cnn_checks_data")


def models():
    rows = load_rows()
    valid, common = pick(rows, "validation"), pick(rows, "validation", subset="common")
    labels, matrices = np.array([r["label"] for r in rows]), dict(zip(valid, load_log_mels([rows[i] for i in valid])))
    stored, seal = np.load(SCORES), json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
    history, paths, initial = read_csv(HISTORY), sorted(MODELS.glob("*.pt")), {}
    count = dict.fromkeys(("Models with incomplete metadata", "Reloaded models with other validation logits", "Thresholds that cannot be reproduced",
                           "Checkpoints that are not the first epoch with the lowest common loss", "Normalisation statistics that differ from the training part",
                           "Models with a wrong score direction", "Single-file inference differs from the stored logit"), 0)
    needed = {"architecture", "band_mean", "band_std", "dataset", "checkpoint_epoch", "history", "decision_thresholds", "preprocessing_version",
              "feature_extraction_version", "training_split_sha256", "seed", "library_versions", "threads"}
    train = {d: cnn.fit_statistics(load_log_mels(training_order(rows, d))) for d in "AB"}
    processed = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] == "validation"}
    for path in paths:
        model, m = cnn.load(path)
        name, statistics = m["model_id"], (m["band_mean"], m["band_std"])
        initial.setdefault(m["seed"], set()).add(m["initial_state_sha256"])
        count["Models with incomplete metadata"] += bool(needed - set(m)) or m["training_split_sha256"] != seal[f"split_dataset_{m['dataset'].lower()}.csv"]
        found = cnn.logits(model, [matrices[i] for i in common], statistics)
        whole = dict(zip(valid, stored[name]))
        count["Reloaded models with other validation logits"] += not (np.array_equal(found, np.load(MODELS / name / "common_logits.npy")) and np.allclose(found, [whole[i] for i in common], rtol=0, atol=1e-4))
        count["Thresholds that cannot be reproduced"] += equal_error_threshold(labels[common], found) != m["decision_thresholds"]["common_validation_eer"]
        losses = [r["common_loss"] for r in m["history"]]
        count["Checkpoints that are not the first epoch with the lowest common loss"] += int(np.argmin(losses)) + 1 != m["checkpoint_epoch"] or loss_of(labels[common], found) != min(losses) or len(losses) != sum(r["model_id"] == name for r in history)
        count["Normalisation statistics that differ from the training part"] += not np.array_equal(train[m["dataset"]], statistics)
        count["Models with a wrong score direction"] += found[labels[common] == 1].mean() <= found[labels[common] == 0].mean()
        if m["seed"] == 42:
            for source in ("common_voice", "alania", "mms"):  # The MP3 that entered the shared chain, first five clips per source.
                for i in [i for i in valid if rows[i]["source"] == source][:5]:
                    score = classify_file(codec_input(processed[source, rows[i]["sample_id"]]), path)["decision_score"]
                    count["Single-file inference differs from the stored logit"] += abs(score - whole[i]) > 1e-4
        print(name, "weights", state_hash(model.state_dict())[:16], "largest difference between batchings", np.abs(found - [whole[i] for i in common]).max())
    print({s: [h[:16] for h in found] for s, found in initial.items()})
    report([("Main models missing", 2 - sum(p.stem.endswith("seed42") for p in paths)), ("Seeds with different initial weights for A and B", sum(len(h) != 1 for h in initial.values())), *count.items()], "cnn_checks_models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("data", "models"))
    {"data": data, "models": models}[parser.parse_args().stage]()
