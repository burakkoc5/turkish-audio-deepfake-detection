"""Extract classical features and log-Mel spectrograms from processed audio.

    pilot    50 training clips per source (seed 42)
    full     all training and validation clips; resumable
    test     test clips, kept apart; fixed transforms only, for the final evaluation

One .npz file per clip holds the 282-value vector and the variable-length log-Mel matrix.
Labels, sources and speakers stay in the manifests and never enter a feature. Datasets A
and B share the files. Nothing is standardised here.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # The clips run in parallel, not the matrix products.

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import extract, feature_names, load_config  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402
from preprocess_dataset import sample_hash  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
FEATURES = ROOT / "data" / "features"
SOURCES = ("common_voice", "alania", "mms")
WORKERS = 6
SEED = 42


def code_hash():
    """Hash of src/features, so changed code never reuses an old cache."""
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "features").glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def feature_hash(vector, log_mel):
    return hashlib.sha256(vector.tobytes() + str(log_mel.shape).encode() + log_mel.tobytes()).hexdigest()


def load_jobs(splits):
    config, code = load_config(), code_hash()
    return [{"sample_id": r["sample_id"], "source": r["source"], "split": r["split"], "audio_file": r["output_file"],
             "preprocessing_version": r["preprocessing_version"], "feature_extraction_version": config["version"],
             "config_hash": config["config_hash"], "code_hash": code, "input_audio_hash": r["output_audio_hash"]}
            for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] in splits]


def output_path(job):
    return FEATURES / f"v{job['feature_extraction_version']}" / job["split"] / job["source"] / f"{job['sample_id']}.npz"


def process(job):
    record, start = dict(job), time.perf_counter()
    try:
        samples, rate = sf.read(str(ROOT / job["audio_file"]), dtype="float32")
        if sample_hash(samples, rate) != job["input_audio_hash"]:
            raise ValueError("processed audio differs from its manifest hash")
        begin = time.perf_counter()
        vector, log_mel, counts = extract(samples, rate, load_config())
        seconds = time.perf_counter() - begin
        if not (np.isfinite(vector).all() and np.isfinite(log_mel).all()):
            raise ValueError("non-finite feature")
        final = output_path(job)
        final.parent.mkdir(parents=True, exist_ok=True)
        temporary = final.with_suffix(".part")
        with temporary.open("wb") as handle:
            np.savez(handle, vector=vector, log_mel=log_mel)
        temporary.replace(final)
        record.update({"feature_file": final.relative_to(ROOT).as_posix(), "output_feature_hash": feature_hash(vector, log_mel),
                       "audio_seconds": round(len(samples) / rate, 4), **counts, "bytes": final.stat().st_size,
                       "extract_ms": round(1000 * seconds, 2), "total_ms": round(1000 * (time.perf_counter() - start), 2),
                       "status": "pass", "failure_reason": ""})
    except Exception as error:  # A failed clip stays in the manifest with its reason.
        record.update({"status": "fail", "failure_reason": f"{type(error).__name__}: {error}"[:200]})
    memory = psutil.Process().memory_info()
    record["worker_peak_mb"] = round(getattr(memory, "peak_wset", memory.rss) / 1e6, 1)
    return record


def read_log(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                done[record["source"], record["sample_id"]] = record
            except (json.JSONDecodeError, KeyError):
                continue  # A line cut off by an interruption is redone.
    return done


KEYS = ("preprocessing_version", "feature_extraction_version", "config_hash", "code_hash", "input_audio_hash")


def reusable(job, record):
    """A cached result counts only if every key matches and the file has the logged size."""
    if not record or record["status"] != "pass" or any(record[k] != job[k] for k in KEYS):
        return False
    path = output_path(job)
    return path.exists() and path.stat().st_size == record["bytes"]


def run(jobs, name):
    log = FEATURES / f"{name}_v{jobs[0]['feature_extraction_version']}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log)
    todo = [j for j in jobs if not reusable(j, done.get((j["source"], j["sample_id"])))]
    print(f"done before: {len(jobs) - len(todo)}, to process: {len(todo)}", flush=True)
    start = time.time()
    if todo:
        with log.open("a", encoding="utf-8") as handle, ProcessPoolExecutor(WORKERS) as pool:
            handle.write("\n")
            for count, future in enumerate(as_completed([pool.submit(process, j) for j in todo]), 1):
                record = future.result()
                done[record["source"], record["sample_id"]] = record
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                if count % 2000 == 0:
                    print(f"{count}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
    wall = time.time() - start
    rows = [done[j["source"], j["sample_id"]] for j in jobs]
    write_csv(MANIFESTS / f"features_{name}.csv", rows)
    (MANIFESTS / "feature_names.json").write_text(json.dumps(feature_names(load_config()), indent=0), encoding="utf-8")
    failed = [r for r in rows if r["status"] != "pass"]
    for r in failed:
        print("FAILED", r["source"], r["sample_id"], r["failure_reason"])
    print(f"passed {len(rows) - len(failed)}, failed {len(failed)}, wall time {wall:.1f} s, "
          f"highest worker memory {max(r['worker_peak_mb'] for r in rows):.0f} MB")
    return rows, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "full", "test"))
    stage = parser.parse_args().stage
    if stage == "pilot":
        jobs, rng = load_jobs({"train"}), random.Random(SEED)
        jobs = [j for s in SOURCES for j in rng.sample([j for j in jobs if j["source"] == s], 50)]
    else:
        jobs = load_jobs({"test"} if stage == "test" else {"train", "validation"})
    rows, _ = run(jobs, stage)
    if stage == "pilot":
        good = [r for r in rows if r["status"] == "pass"]
        seconds, target = sum(r["audio_seconds"] for r in good), load_jobs({"train", "validation"})
        lengths = {r["sample_id"]: float(r["processed_duration"]) for r in read_csv(MANIFESTS / "processed_full.csv")}
        scale = sum(lengths[j["sample_id"]] for j in target) / seconds
        print(f"estimate for {len(target)} clips: {sum(r['total_ms'] for r in good) * scale / 1000 / WORKERS:.0f} s with "
              f"{WORKERS} ideal workers, {sum(r['bytes'] for r in good) * scale / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
