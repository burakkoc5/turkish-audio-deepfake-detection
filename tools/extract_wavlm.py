"""Frozen WavLM embeddings of the processed training and validation clips.

    download     the pinned official model files
    benchmark    150 training clips (seed 42): threads, batch size, speed, memory, estimate
    extract      all training and validation clips; resumable

Cache: one float32 array (clips, layers, 1536) in the row order of features_full.csv, plus
one log line per clip with its keys and a hash per layer. Test clips are never listed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import psutil
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import wavlm  # noqa: E402
from features.wavlm.encoder import MODEL_DIR  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402
from preprocess_dataset import sample_hash  # noqa: E402

MANIFESTS, REPORTS = ROOT / "data" / "manifests", ROOT / "reports"
SOURCES = ("common_voice", "alania", "mms")
SEED, SAVE_EVERY = 42, 25
SETTINGS = ("wavlm_version", "preprocessing_version", "wavlm_revision", "model_hash", "feature_extractor_config_hash", "config_hash",
            "code_version", "layers", "pooling_method", "embedding_dimension", "dtype")


def cache_folder(config):
    return ROOT / "data" / "features" / "wavlm" / f"v{config['version']}"


def load_rows():
    rows = read_csv(MANIFESTS / "features_full.csv")
    if {r["split"] for r in rows} != {"train", "validation"}:
        raise SystemExit("only training and validation clips are allowed here")
    return rows


def read_audio(row):
    samples, rate = sf.read(str(ROOT / row["audio_file"]), dtype="float32")
    if sample_hash(samples, rate) != row["input_audio_hash"]:
        raise ValueError("processed audio differs from its manifest hash")
    return samples, rate


def settings_of(config):
    m = config["model"]
    return dict(zip(SETTINGS, (config["version"], config["preprocessing_version"], m["revision"], m["weights_sha256"], m["feature_extractor_sha256"],
                               config["config_hash"], wavlm.code_hash(), config["layers"], config["pooling"], 2 * config["hidden_size"], config["dtype"])))


def layer_hashes(matrix):
    return [hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in matrix]


def download():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download
    m = wavlm.load_config()["model"]
    snapshot_download(m["id"], revision=m["revision"], local_dir=MODEL_DIR, allow_patterns=["*.json", "README.md", "pytorch_model.bin"])
    wavlm.WavlmEncoder()
    print("model files match the pinned hashes and load without missing weights")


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


def open_cache(folder, clips, layers, size):
    path = folder / "embeddings.npy"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(clips, layers, size)).flush()
    store = np.lib.format.open_memmap(path, mode="r+")
    if store.shape != (clips, layers, size) or store.dtype != np.float32:
        raise SystemExit("the stored array has another shape; use a new version folder")
    return store


def missing_rows(rows, done, store):
    """Rows without a logged result, with other audio, or whose stored bytes no longer match their hashes."""
    todo, damaged = [], 0
    for i, r in enumerate(rows):
        record = done.get((r["source"], r["sample_id"]))
        if record and record["status"] == "pass" and record["row"] == i and record["input_audio_hash"] == r["input_audio_hash"]:
            if layer_hashes(store[i]) == record["output_hash"]:
                continue
            damaged += 1
        todo.append(i)
    return todo, damaged


def extract(rows, folder, config, encoder=None):
    settings, log = settings_of(config), folder / "records.jsonl"
    store = open_cache(folder, len(rows), len(config["layers"]), 2 * config["hidden_size"])
    done = read_log(log)
    if any(r[k] != settings[k] for r in done.values() for k in SETTINGS):
        raise SystemExit("the cache was made with other settings or code; raise the version in configs/wavlm.yaml")
    todo, damaged = missing_rows(rows, done, store)
    print(f"done before: {len(rows) - len(todo)}, damaged: {damaged}, to process: {len(todo)}", flush=True)
    if todo:
        encoder = encoder or wavlm.WavlmEncoder(config)
        before, start, waiting, audio = wavlm.weights_hash(encoder.model), time.time(), [], 0.0
        with log.open("a", encoding="utf-8") as handle:
            handle.write("\n")
            for count, i in enumerate(todo, 1):
                record = {"sample_id": rows[i]["sample_id"], "source": rows[i]["source"], "split": rows[i]["split"], "row": i,
                          "input_audio_hash": rows[i]["input_audio_hash"], **settings}
                begin = time.perf_counter()
                try:
                    samples, rate = read_audio(rows[i])
                    matrix = encoder.embed(samples, rate)
                    if not np.isfinite(matrix).all():
                        raise ValueError("non-finite embedding")
                    store[i] = matrix
                    audio += len(samples) / rate
                    record.update({"output_hash": layer_hashes(matrix), "status": "pass", "failure_reason": ""})
                except Exception as error:  # A failed clip stays in the log with its reason.
                    record.update({"output_hash": [], "status": "fail", "failure_reason": f"{type(error).__name__}: {error}"[:200]})
                record["total_ms"] = round(1000 * (time.perf_counter() - begin), 2)
                waiting.append(json.dumps(record))
                if len(waiting) == SAVE_EVERY or count == len(todo):  # The array reaches the disk before its log lines.
                    store.flush()
                    handle.write("\n".join(waiting) + "\n")
                    handle.flush()
                    waiting = []
                if count % 1000 == 0:
                    print(f"{count}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
        wall = time.time() - start
        memory = psutil.Process().memory_info()
        print(f"wall time {wall:.0f} s, real-time factor {wall / audio:.4f}, peak memory {getattr(memory, 'peak_wset', memory.rss) / 1e6:.0f} MB, "
              f"weights unchanged: {wavlm.weights_hash(encoder.model) == before}")
        done = read_log(log)
    failed = [r for r in rows if done[r["source"], r["sample_id"]]["status"] != "pass"]
    print(f"passed {len(rows) - len(failed)}, failed {len(failed)}")
    return done


def write_manifest(rows, done, config):
    """One line per stored embedding, that is, four per clip."""
    table = []
    for i, r in enumerate(rows):
        d = done[r["source"], r["sample_id"]]
        shared = {k: d[k] for k in ("sample_id", "source", "split", "row", "input_audio_hash", *SETTINGS) if k != "layers"}
        table += [{**shared, "layer_number": layer, "output_hash": h, "status": d["status"]} for layer, h in zip(config["layers"], d["output_hash"])]
    write_csv(MANIFESTS / "wavlm_embeddings.csv", table)


def pilot_rows(rows):
    """50 training clips per source, spread evenly over short, medium and long clips."""
    rng, chosen = random.Random(SEED), []
    for source in SOURCES:
        some = sorted((r for r in rows if r["split"] == "train" and r["source"] == source), key=lambda r: (float(r["audio_seconds"]), r["sample_id"]))
        third = len(some) // 3
        for part, count in ((some[:third], 17), (some[third:2 * third], 16), (some[2 * third:], 17)):
            chosen += rng.sample(part, count)
    return chosen


def timed(encoder, clips, batch):
    """Seconds, mean CPU load (share of all logical processors) for clips sorted by length."""
    clips, me = sorted(clips, key=len), psutil.Process()
    cpu, start = sum(me.cpu_times()[:2]), time.perf_counter()
    for i in range(0, len(clips), batch):
        for found in encoder.hidden(clips[i:i + batch], 16000):
            for layer in found.values():
                wavlm.pool(layer)
    seconds = time.perf_counter() - start
    return seconds, (sum(me.cpu_times()[:2]) - cpu) / seconds / psutil.cpu_count()


def benchmark():
    config, rows, table = wavlm.load_config(), load_rows(), []
    pilot = pilot_rows(rows)
    audio = [read_audio(r)[0] for r in pilot]
    lengths = [len(a) / 16000 for a in audio]
    print(f"pilot: {len(pilot)} clips, {min(lengths):.2f}-{max(lengths):.2f} s, {sum(lengths):.0f} s in total")
    start = time.perf_counter()
    encoder = wavlm.WavlmEncoder(config)
    load = time.perf_counter() - start
    start = time.perf_counter()
    encoder.embed(audio[0], 16000)
    warm = time.perf_counter() - start

    def add(stage, clips, threads, batch, runs=2, note=""):
        torch.set_num_threads(threads)
        seconds, cpu = min(timed(encoder, clips, batch) for _ in range(runs))
        total, memory = sum(map(len, clips)) / 16000, psutil.Process().memory_info()
        table.append({"stage": stage, "clips": len(clips), "audio_seconds": round(total, 1), "threads": threads, "batch_size": batch, "forward_seconds": round(seconds, 2),
                      "real_time_factor": round(seconds / total, 5), "clips_per_second": round(len(clips) / seconds, 2), "audio_seconds_per_second": round(total / seconds, 1),
                      "cpu_load": round(cpu, 3), "process_peak_mb": round(getattr(memory, "peak_wset", memory.rss) / 1e6), "note": note})
        print(*table[-1].values(), sep=" | ", flush=True)
        return seconds

    small = [audio[i] for i in range(0, 150, 5)]
    speed = {t: add("threads", small, t, 1) for t in (4, 6, 8, 12)}
    best = min(t for t in speed if speed[t] <= 1.03 * min(speed.values()))  # Fewest threads within 3% of the fastest.
    for batch in (2, 4, 8):
        add("padded batches", small, best, batch, note="speed only; padding changes the embeddings")
    groups = {}
    for r in rows:
        if r["split"] == "train":
            groups.setdefault(r["audio_seconds"], []).append(r)
    common = sorted(sorted(groups, key=lambda k: -len(groups[k]))[:5], key=float)
    equal = [read_audio(r)[0] for k in common for r in groups[k][:8]]
    for batch in (1, 4, 8):
        add("equal-length batches", equal, best, batch, note="no padding")
    seconds = add("pilot", audio, best, 1, runs=1, note="all 150 clips, chosen setting")
    everything = sum(float(r["audio_seconds"]) for r in rows)
    estimate, size = seconds / sum(lengths) * everything, len(rows) * len(config["layers"]) * 2 * config["hidden_size"] * 4
    table.append({**dict.fromkeys(table[0], ""), "stage": "estimate", "clips": len(rows), "audio_seconds": round(everything, 1), "threads": best, "batch_size": 1,
                  "forward_seconds": round(estimate), "note": f"model load {load:.2f} s, first clip {warm:.3f} s, embeddings {size / 1e6:.1f} MB"})
    write_csv(REPORTS / "wavlm_benchmark.csv", table)
    print(f"best threads {best}; load {load:.2f} s, first clip {warm:.3f} s; estimate {estimate / 60:.1f} min for {everything / 3600:.2f} h of audio, {size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("download", "benchmark", "extract"))
    parser.add_argument("--sample", type=int, help="extract only this many training clips; needs --output")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if a.stage != "extract":
        return {"download": download, "benchmark": benchmark}[a.stage]()
    config, rows = wavlm.load_config(), load_rows()
    if bool(a.sample) != bool(a.output):
        raise SystemExit("--sample and --output belong together")
    if a.sample:
        extract(random.Random(SEED).sample([r for r in rows if r["split"] == "train"], a.sample), a.output, config)
    else:
        if os.name == "nt":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # The computer stays usable.
        write_manifest(rows, extract(rows, cache_folder(config), config), config)


if __name__ == "__main__":
    main()
