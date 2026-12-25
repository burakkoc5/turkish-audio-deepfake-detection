"""Shortcut diagnostics of the experiment arms, with the E01 model and settings.

    measure    duration, silence, level and bandwidth of every arm clip (cached per arm)
    report     E01a per arm, single-measure AUC, and the word-edge risk of the 0 ms margin

No detector is involved. Only training and validation clips are read.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from build_arms import ARMS, CONFIG, MANIFESTS, REPORTS, ROOT, load_arm
from audio_prep import load_config as load_preprocessing
from data_common import read_csv, write_csv
from models.metrics import ClusterBootstrap, auc, equal_error_rate
from preprocess_dataset import load_jobs
from run_e01 import AUDIO, make_model
from svm_data import MEMBER, SUBSETS
from validate_preprocessing import cut_risk, features, load_inspected

WORKERS = 6


def cache(arm):
    return MANIFESTS / f"arm_{arm}_measures.csv"


def measure_one(job):
    row, original = job
    found = features(ROOT / row["audio_file"])
    line = {"source": row["source"], "sample_id": row["sample_id"], "input_audio_hash": row["input_audio_hash"], **{k: found[k] for k in (*AUDIO, "band_6500_8000_db")}}
    if original:
        line.update(cut_risk({**original, "trimmed_start_s": row["trimmed_start_s"], "trimmed_end_s": row["trimmed_end_s"]}, load_preprocessing()))
    return line


def measure():
    jobs = {(j["source"], j["sample_id"]): j for j in load_jobs()}
    with ProcessPoolExecutor(WORKERS) as pool:
        for arm in ARMS:
            if not cache(arm).exists():
                rows = load_arm(arm)
                write_csv(cache(arm), list(pool.map(measure_one, [(r, jobs[r["source"], r["sample_id"]] if arm == "margin0" else None) for r in rows], chunksize=20)))
                print("measured", arm, len(rows), flush=True)


def load(arm):
    if arm == "clean":
        rows = [r for r in load_inspected("full")[1] if r["split"] in ("train", "validation")]
        speaker = {(r["source"], r["sample_id"]): r["speaker"] for r in read_csv(MANIFESTS / "split_master.csv")}
        for r in rows:
            r["speaker"] = speaker[r["source"], r["sample_id"]]
            r.update({k: r[f"after_{k}"] for k in (*AUDIO, "band_6500_8000_db")})
    else:
        known = {(r["source"], r["sample_id"]): r for r in read_csv(cache(arm))}
        rows = load_arm(arm)
        for r in rows:
            found = known[r["source"], r["sample_id"]]
            if found["input_audio_hash"] != r["input_audio_hash"]:
                raise SystemExit(f"{arm}: measurements belong to other audio")
            r.update({k: float(found[k]) for k in (*AUDIO, "band_6500_8000_db")})
            r.update({k: found[k] == "True" for k in ("cut_risk_start", "cut_risk_end") if k in found})
    for r in rows:
        r["label"] = int(r["source"] != "common_voice")
    return rows


def report():
    table, single, edges = [], [], []
    for arm in ("clean", *ARMS):
        rows = load(arm)
        matrix = lambda some: np.array([[r[n] for n in AUDIO] for r in some], dtype=float)  # noqa: E731
        for subset in ("common", "mms"):
            some = [r for r in rows if r["split"] == "validation" and r["role"] in SUBSETS[subset]]
            labels = np.array([r["label"] for r in some])
            boot = ClusterBootstrap(labels, [r["sample_id"] if r["source"] == "mms" else r["speaker"] for r in some], CONFIG["bootstrap"]["draws"], CONFIG["bootstrap"]["seed"])
            for dataset in "AB":
                train = [r for r in rows if r["split"] == "train" and MEMBER[dataset](r)]
                scores = make_model().fit(matrix(train), [r["label"] for r in train]).predict_proba(matrix(some))[:, 1]
                low, high = boot.interval(scores)
                table.append({"arm": arm, "trained_on": dataset, "evaluated_on": subset, "clips": len(some), "auc": round(auc(labels, scores), 4), "auc_ci_low": round(low, 4), "auc_ci_high": round(high, 4), "eer": round(equal_error_rate(labels, scores), 4)})
            for name in (*AUDIO, "band_6500_8000_db"):
                x = np.array([r[name] for r in some], dtype=float)
                single.append({"arm": arm, "evaluated_on": subset, "measure": name, "auc_higher_in_synthetic": round(auc(labels, x), 4), "median_real": round(float(np.median(x[labels == 0])), 3), "median_synthetic": round(float(np.median(x[labels == 1])), 3)})
        if arm in ("clean", "margin0"):
            for source in ("common_voice", "alania", "mms"):
                some = [r for r in rows if r["source"] == source]
                edges.append({"arm": arm, "source": source, "clips": len(some), **{f"{k}_{u}": round(float(v), 5) for k in ("cut_risk_start", "cut_risk_end") for u, v in (("clips", sum(r[k] for r in some)), ("share", np.mean([r[k] for r in some])))}})
    write_csv(REPORTS / "phase6c_shortcuts.csv", table)
    write_csv(REPORTS / "phase6c_shortcuts_single.csv", single)
    write_csv(REPORTS / "phase6c_edge_risk.csv", edges)
    for r in table + edges:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("measure", "report"))
    {"measure": measure, "report": report}[parser.parse_args().stage]()
