"""Train the SVM baselines on clean audio.

    benchmark     time and memory of the main model on Dataset A
    baseline      eight feature sets on A and B with fixed parameters (16 models)
    sensitivity   main model, nine settings of C and gamma on A and B

Models and per-clip scores stay in artifacts/. Test clips are never loaded.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # Models run in parallel; libsvm uses one thread each.
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import platform
import time

import numpy as np
import psutil

from svm_data import MODELS, PREDICTIONS, REPORTS, file_hash, load_matrix, load_rows, pick
from data_common import read_csv, write_csv
from features import feature_names, select_columns
from features import load_config as feature_config
from models import svm
from models.metrics import auc, equal_error_rate, equal_error_threshold


def fit(job):
    """Train one model, set its threshold on common validation, optionally store it."""
    config, features, rows, matrix = svm.load_config(), feature_config(), load_rows(), load_matrix()
    names = feature_names(features)
    group, exclude, size = config["feature_sets"][job["feature_set"]]
    columns = select_columns(names, group, exclude)
    assert len(columns) == size
    labels = np.array([r["label"] for r in rows])
    train, valid = pick(rows, "train", job["dataset"]), pick(rows, "validation")
    x, y, v = matrix[np.ix_(train, columns)], labels[train], matrix[np.ix_(valid, columns)]
    pipeline = svm.make_svm(config, **job["changes"])
    start = time.perf_counter()
    pipeline.fit(x, y)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    found = svm.scores(pipeline, v)
    inference = time.perf_counter() - start
    whole = np.full(len(rows), np.nan)
    whole[valid] = found
    common, machine = pick(rows, "validation", subset="common"), pipeline["svm"]
    threshold = equal_error_threshold(labels[common], whole[common])
    if job["save"]:
        seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
        svm.save(MODELS / f"{job['model_id']}.joblib", pipeline, {
            "model_id": job["model_id"], "dataset": job["dataset"], "feature_set": job["feature_set"], "feature_group": group,
            "energy_columns_excluded": exclude, "feature_names": [names[i] for i in columns], "hyperparameters": machine.get_params(),
            "gamma_used": float(machine._gamma), "preprocessing_version": rows[0]["preprocessing_version"],
            "feature_extraction_version": features["version"], "feature_config_hash": features["config_hash"],
            "training_split_sha256": seal[f"split_dataset_{job['dataset'].lower()}.csv"], "training_clips": len(train),
            "positive_class": "synthetic", "decision_thresholds": {"default": 0.0, "common_validation_eer": threshold},
            "library_versions": {"python": platform.python_version(), **{p: version(p) for p in ("scikit-learn", "numpy", "scipy", "joblib")}},
            "seed": config["seed"]})
    return {"model_id": job["model_id"], "dataset": job["dataset"], "feature_set": job["feature_set"], "features": size,
            "C": machine.C, "gamma_setting": machine.gamma, "gamma_used": float(machine._gamma), "converged": int(machine.fit_status_ == 0),
            "support_vectors": int(machine.n_support_.sum()), "support_vector_ratio": round(machine.n_support_.sum() / len(train), 4),
            "threshold_common_validation_eer": threshold, "common_auc": auc(labels[common], whole[common]),
            "common_eer": equal_error_rate(labels[common], whole[common]), "train_seconds": round(train_seconds, 2),
            "inference_ms_per_clip": round(1000 * inference / len(valid), 3),
            "peak_mb": round(getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss) / 1e6)}, found


def run(jobs):
    start = time.time()
    with ProcessPoolExecutor(svm.load_config()["workers"]) as pool:
        results = list(pool.map(fit, jobs))
    for row, _ in results:
        print(*row.values(), sep=" | ", flush=True)
    print(f"{len(jobs)} models, wall time {time.time() - start:.0f} s, highest worker memory {max(r['peak_mb'] for r, _ in results)} MB")
    return results


def store(results):
    """Add the scores and registry rows of stored models."""
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path, registry = PREDICTIONS / "svm_validation_scores.npz", REPORTS / "svm_model_registry.csv"
    scores = dict(np.load(path)) if path.exists() else {}
    known = {r["model_id"]: r for r in read_csv(registry)} if registry.exists() else {}
    for row, found in results:
        scores[row["model_id"]] = found
        known[row["model_id"]] = {**row, "file_sha256": file_hash(MODELS / f"{row['model_id']}.joblib")}
    np.savez(path, **scores)
    write_csv(registry, list(known.values()))


def benchmark(config):
    memory = psutil.virtual_memory()
    print(f"free memory {memory.available / 1e9:.1f} of {memory.total / 1e9:.1f} GB, {psutil.cpu_count(False)} cores")
    row = run([{"model_id": "benchmark", "dataset": "A", "feature_set": config["main_model"], "changes": {}, "save": False}])[0][0]
    print(f"upper estimate for 34 fits with {config['workers']} workers: {34 * row['train_seconds'] / config['workers']:.0f} s, "
          f"{config['workers'] * row['peak_mb'] / 1000:.1f} GB")


def baseline(config):
    store(run([{"model_id": f"{name}_{d}", "dataset": d, "feature_set": name, "changes": {}, "save": True}
               for name in config["feature_sets"] for d in "AB"]))


def sensitivity(config):
    main, grid = config["main_model"], config["sensitivity"]
    size = config["feature_sets"][main][2]
    jobs = [{"model_id": f"{main}_{d}_C{c:g}_g{g:g}", "dataset": d, "feature_set": main, "changes": {"C": c, "gamma": g / size}, "save": False}
            for d in "AB" for c in grid["C"] for g in grid["gamma_times_d"]]
    results = run(jobs)
    table, chosen = [], []
    for d in "AB":
        some = [(r, job) for (r, _), job in zip(results, jobs) if r["dataset"] == d]
        best = min(some, key=lambda p: (-p[0]["common_auc"], p[0]["C"], p[0]["gamma_used"]))[1]
        chosen.append({**best, "model_id": f"{main}_{d}_tuned", "save": True})
        table += [{**{k: r[k] for k in r if k not in ("feature_set", "features", "gamma_setting", "peak_mb")},
                   "gamma_times_d": round(r["gamma_used"] * size, 6), "selected": int(job is best)} for r, job in some]
    write_csv(REPORTS / "svm_hyperparameters.csv", table)
    store(run(chosen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("benchmark", "baseline", "sensitivity"))
    {"benchmark": benchmark, "baseline": baseline, "sensitivity": sensitivity}[parser.parse_args().stage](svm.load_config())
