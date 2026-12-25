"""Build the processed audio for the sealed splits.

    pilot    50 training clips per source (seed 42)
    full     all 11,200 clips; resumable

Generated clips first get the MP3 profile of the real clip in their pair.
Then every clip goes through the same label-blind function in src/audio_prep. Raw files
are only read. Each clip is processed once and shared by Datasets A and B.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_prep import load_config, preprocess_file  # noqa: E402
from audio_prep.codec_history import encode_mp3, find_ffmpeg  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
INTERIM = ROOT / "data" / "interim" / "mp3_history"
PROCESSED = ROOT / "data" / "processed"
WORKERS = 6
SEED = 42


def sample_hash(samples, rate):
    return hashlib.sha256(str(rate).encode() + np.asarray(samples, dtype=np.float32).tobytes()).hexdigest()


def load_jobs():
    """Every clip of A and B once, with the MP3 profile of the real clip in its pair."""
    rows = read_csv(MANIFESTS / "split_master.csv")
    profile = {r["pair_id"]: r["codec_profile"] for r in rows if r["source"] == "common_voice"}
    return [{"sample_id": r["sample_id"], "source": r["source"], "split": r["split"], "role": r["role"],
             "pair_id": r["pair_id"], "file": r["file"], "assigned_codec_profile": profile[r["pair_id"]],
             "codec_origin": "original" if r["source"] == "common_voice" else "added"} for r in rows]


def codec_input(job):
    """The file that enters the shared chain."""
    if job["codec_origin"] == "original":
        return ROOT / job["file"]
    return INTERIM / job["source"] / f"{job['sample_id']}.mp3"


def output_path(job, version):
    return PROCESSED / f"v{version}" / job["source"] / f"{job['sample_id']}.wav"


def process(job):
    config = load_config()
    raw = ROOT / job["file"]
    record = {**job, "input_audio_hash": hashlib.sha256(raw.read_bytes()).hexdigest(),
              "preprocessing_version": config["version"], "config_fingerprint": config["fingerprint"],
              "source_sample_rate": sf.info(str(raw)).samplerate}
    try:
        if job["codec_origin"] == "added":
            encode_mp3(raw, codec_input(job), job["assigned_codec_profile"], find_ffmpeg(), config["resampling"])
        result = preprocess_file(codec_input(job), config)
        final = output_path(job, config["version"])
        final.parent.mkdir(parents=True, exist_ok=True)
        temporary = final.with_suffix(".part")
        sf.write(str(temporary), result.samples, result.rate, format="WAV", subtype="FLOAT")
        temporary.replace(final)
        reasons = [name for name, bad in (
            ("too_short", result.info["processed_duration"] < config["quality"]["min_processed_seconds"]),
            ("non_finite", not np.isfinite(result.samples).all()),
            ("peak_above_limit", np.abs(result.samples).max() > 10 ** (config["level"]["peak_limit_dbfs"] / 20) + 1e-4),
        ) if bad]
        record.update({k: round(v, 5) if isinstance(v, float) else v for k, v in result.info.items()})
        record.update({"output_file": final.relative_to(ROOT).as_posix(),
                       "output_audio_hash": sample_hash(result.samples, result.rate),
                       "quality_control_status": "fail" if reasons else "pass", "failure_reason": ";".join(reasons)})
    except Exception as error:  # A failed clip stays in the manifest with its reason.
        record.update({"quality_control_status": "fail", "failure_reason": f"{type(error).__name__}: {error}"[:200]})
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


def run(jobs, name):
    """Process the jobs that have no valid record for the current settings."""
    config = load_config()
    log = PROCESSED / f"{name}_v{config['version']}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log)

    def finished(job):
        record = done.get((job["source"], job["sample_id"]))
        return (record and record["config_fingerprint"] == config["fingerprint"]
                and record["assigned_codec_profile"] == job["assigned_codec_profile"]
                and record["quality_control_status"] == "pass" and output_path(job, config["version"]).exists())

    todo = [j for j in jobs if not finished(j)]
    print(f"done before: {len(jobs) - len(todo)}, to process: {len(todo)}", flush=True)
    start = time.time()
    if todo:
        with log.open("a", encoding="utf-8") as handle, ProcessPoolExecutor(WORKERS) as pool:
            handle.write("\n")
            for count, future in enumerate(as_completed([pool.submit(process, j) for j in todo]), 1):
                record = future.result()
                done[record["source"], record["sample_id"]] = record
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if count % 2000 == 0:
                    print(f"{count}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
    rows = [done[j["source"], j["sample_id"]] for j in jobs]
    write_csv(MANIFESTS / f"processed_{name}.csv", rows)
    print("status", dict(Counter((r["source"], r["quality_control_status"]) for r in rows)),
          f"wall time {time.time() - start:.0f} s")
    for r in rows:
        if r["quality_control_status"] != "pass":
            print("FAILED", r["source"], r["sample_id"], r["failure_reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "full"))
    args = parser.parse_args()
    jobs = load_jobs()
    if args.stage == "pilot":
        rng = random.Random(SEED)
        train = [j for j in jobs if j["split"] == "train"]
        jobs = [j for s in ("common_voice", "alania", "mms")
                for j in rng.sample([j for j in train if j["source"] == s], 50)]
    run(jobs, args.stage)


if __name__ == "__main__":
    main()
