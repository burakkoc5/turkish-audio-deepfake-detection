"""Integrity checks around the SVM baselines.

    data      before training: seal, versions, cache, columns, alignment, separation
    models    after training: stored files, thresholds, reload, single-file inference
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np

from svm_data import MANIFESTS, MATRIX, MODELS, PREDICTIONS, REPORTS, ROOT, SUBSETS, file_hash, load_matrix, load_rows, pick, stored_names
from audio_prep import load_config as preprocessing_config
from data_common import read_csv, write_csv
from extract_features import code_hash, feature_hash
from features import feature_names, select_columns
from features import load_config as feature_config
from models import svm
from models.inference import classify_file
from models.metrics import equal_error_threshold
from preprocess_dataset import codec_input


def report(checks, name):
    write_csv(REPORTS / f"{name}.csv", [{"check": n, "violations": v, "result": "fail" if v else "pass"} for n, v in checks])
    for n, v in checks:
        print("FAIL" if v else "PASS", "|", n, "|", v)
    raise SystemExit(any(v for _, v in checks))


def read_vector(row):
    with np.load(ROOT / row["feature_file"]) as data:
        vector, log_mel = data["vector"], data["log_mel"]
    return vector, feature_hash(vector, log_mel) != row["output_feature_hash"]


def data():
    rows, settings, features = load_rows(), svm.load_config(), feature_config()
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(read_vector, rows))
    vectors, names = np.array([v for v, _ in found]), feature_names(features)
    processed = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] != "test"}
    part = lambda split, key, source=None: {r[key] for r in rows if r["split"] == split and (source is None or r["source"] == source)}
    sizes = {("train", "A"): 8000, ("train", "B"): 8000, ("validation", "A"): 1000, ("validation", "B"): 1000}
    subsets = {"common": (400, 400), "own_A": (500, 500), "own_B": (500, 500), "mms": (100, 100)}
    labels = np.array([r["label"] for r in rows])
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True)
    dimensions = [r["feature"] for r in read_csv(REPORTS / "feature_dimensions.csv")]
    checks = [
        ("Split seal broken", int(seal.returncode != 0)),
        ("Clips with another preprocessing version than 1.0.0", sum(r["preprocessing_version"] != "1.0.0" for r in rows) + (preprocessing_config()["version"] != "1.0.0")),
        ("Clips with another feature version than 1.0.0", sum(r["feature_extraction_version"] != "1.0.0" for r in rows)),
        ("Clips extracted with other settings or code", sum((r["config_hash"], r["code_hash"]) != (features["config_hash"], code_hash()) for r in rows)),
        ("Feature files that differ from their logged hash", sum(bad for _, bad in found)),
        ("Feature inputs that differ from the processed manifest", sum(processed[r["source"], r["sample_id"]]["output_audio_hash"] != r["input_audio_hash"] for r in rows)),
        ("Column order differs between code, stored names and report", int(not names == stored_names() == dimensions)),
        ("Clips missing from or added to the sealed manifest", len({(r["source"], r["sample_id"]) for r in rows} ^ set(processed))),
        ("Clips listed twice", len(rows) - len({(r["source"], r["sample_id"]) for r in rows})),
        ("Split differs from the sealed manifest", sum(r["split"] != r["master_split"] for r in rows)),
        ("Label does not match the source", sum(r["label"] != (r["source"] != "common_voice") for r in rows)),
        ("Test clips loaded", sum(r["split"] == "test" for r in rows)),
        ("Common Voice speakers in both parts", len(part("train", "speaker", "common_voice") & part("validation", "speaker", "common_voice"))),
        ("Alania voices in both parts", len(part("train", "speaker", "alania") & part("validation", "speaker", "alania"))),
        ("Text groups in both parts", len(part("train", "text_group") & part("validation", "text_group"))),
        ("Vectors with NaN or infinity", int((~np.isfinite(vectors)).any(axis=1).sum())),
        ("Training or validation parts of A and B with a wrong size or balance",
         sum(len(i := pick(rows, s, d)) != n or labels[i].sum() * 2 != n for (s, d), n in sizes.items())),
        ("Validation subsets with a wrong size", sum((int((labels[i := pick(rows, "validation", subset=s)] == 0).sum()), int(labels[i].sum())) != n for s, n in subsets.items())),
        ("Feature sets with a wrong size", sum(len(select_columns(names, g, e)) != n for g, e, n in settings["feature_sets"].values())),
    ]
    if not any(v for _, v in checks):
        np.savez(MATRIX, vectors=vectors, manifest=file_hash(MANIFESTS / "features_full.csv"))
    print("known exception: the single MMS voice is in training (A) and validation; its texts are not shared")
    report(checks, "svm_checks_data")


def models():
    rows, matrix, names = load_rows(), load_matrix(), feature_names(feature_config())
    labels = np.array([r["label"] for r in rows])
    valid, common = pick(rows, "validation"), pick(rows, "validation", subset="common")
    registry = read_csv(REPORTS / "svm_model_registry.csv")
    stored = np.load(PREDICTIONS / "svm_validation_scores.npz")
    seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
    count = dict.fromkeys(("Model files that differ from the registry", "Reloaded models with other validation scores", "Models with a wrong score direction",
                           "Thresholds that cannot be reproduced", "Thresholds that differ between model and registry", "Models with incomplete metadata",
                           "Scalers not fitted on exactly their own training part", "Single-file inference differs from the stored score"), 0)
    needed = {"model_id", "dataset", "feature_group", "feature_names", "hyperparameters", "preprocessing_version", "feature_extraction_version",
              "feature_config_hash", "training_split_sha256", "decision_thresholds", "library_versions", "seed"}
    for r in registry:
        path = MODELS / f"{r['model_id']}.joblib"
        pipeline, metadata = svm.load(path)
        columns = [names.index(n) for n in metadata["feature_names"]]
        found, train = svm.scores(pipeline, matrix[np.ix_(valid, columns)]), pick(rows, "train", r["dataset"])
        whole = np.full(len(rows), np.nan)
        whole[valid] = found
        threshold = metadata["decision_thresholds"]["common_validation_eer"]
        count["Model files that differ from the registry"] += file_hash(path) != r["file_sha256"]
        count["Reloaded models with other validation scores"] += not np.array_equal(found, stored[r["model_id"]])
        count["Models with a wrong score direction"] += not (np.array_equal(found > 0, pipeline.predict(matrix[np.ix_(valid, columns)]) == 1) and found[labels[valid] == 1].mean() > found[labels[valid] == 0].mean())
        count["Thresholds that cannot be reproduced"] += equal_error_threshold(labels[common], whole[common]) != threshold
        count["Thresholds that differ between model and registry"] += float(r["threshold_common_validation_eer"]) != threshold
        count["Models with incomplete metadata"] += bool(needed - set(metadata)) or metadata["training_split_sha256"] != seal[f"split_dataset_{r['dataset'].lower()}.csv"]
        count["Scalers not fitted on exactly their own training part"] += not np.allclose(pipeline["scaler"].mean_, matrix[np.ix_(train, columns)].mean(axis=0), rtol=1e-9, atol=1e-12)
    processed = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] == "validation"}
    for source in ("common_voice", "alania", "mms"):  # The MP3 that entered the shared chain, first five clips per source.
        for i in [i for i in valid if rows[i]["source"] == source][:5]:
            for model in ("SVM-7_A", "SVM-7_B"):
                score = classify_file(codec_input(processed[source, rows[i]["sample_id"]]), MODELS / f"{model}.joblib")["decision_score"]
                count["Single-file inference differs from the stored score"] += abs(score - stored[model][np.flatnonzero(valid == i)[0]]) > 1e-9
    report([("Registered models missing", 18 - len(registry)), *count.items()], "svm_checks_models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("data", "models"))
    {"data": data, "models": models}[parser.parse_args().stage]()
