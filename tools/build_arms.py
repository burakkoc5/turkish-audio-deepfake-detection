"""Audio and feature caches of the experiment arms (configs/phase6c.yaml).

    audio ARM      write the clips of one arm and its manifest data/manifests/arm_ARM.csv
    classical ARM  282-value vectors and log-Mel matrices, with the unchanged feature code
    wavlm ARM      frozen WavLM embeddings, one clip at a time, with the unchanged code

Arms: lowpass, distorted, margin0, matched_raw, unmatched_raw. The arm `clean` is the existing
cache. Only training and validation clips are listed; a test clip stops the program.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import soundfile as sf
import yaml

from svm_data import MANIFESTS, REPORTS, ROOT
from audio_prep import distort, load_config as load_preprocessing, preprocess_waveform
from audio_prep.preprocess import resample
from data_common import read_csv, write_csv
from extract_features import feature_hash
from features import extract, load_config as feature_config
from preprocess_dataset import codec_input, load_jobs, sample_hash

CONFIG = yaml.safe_load((ROOT / "configs" / "phase6c.yaml").read_text(encoding="utf-8"))
ARMS = tuple(CONFIG["arms"])
AUDIO = ROOT / "data" / "processed" / f"arms_v{CONFIG['version']}"
CACHE = ROOT / "data" / "features" / f"arms_v{CONFIG['version']}"
WORKERS = 12
SIZES = {"train": {"real_core": 3000, "real_swap": 1000, "alania_core": 3000, "alania_replacement": 1000, "mms": 1000},
         "validation": {"real_core": 400, "real_swap": 100, "alania_core": 400, "alania_replacement": 100, "mms": 100}}
FIELDS = ("sample_id", "source", "split", "role", "label", "speaker", "text_group", "pair_id")


def manifest(arm):
    return MANIFESTS / f"arm_{arm}.csv"


def sealed():
    """Sealed training and validation clips with every field the arms need."""
    clean = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv")}
    rows = []
    for r in read_csv(MANIFESTS / "split_master.csv"):
        if r["split"] != "test":
            p = clean[r["source"], r["sample_id"]]
            rows.append({**{k: r[k] for k in FIELDS}, "label": int(r["label"] == "synthetic"), "raw_file": r["file"], "clean_file": p["output_file"], "clean_hash": p["output_audio_hash"]})
    return rows


def unmatched():
    """Condition U: a random draw inside the leak-free zones. No matching and no speaker cap."""
    rng, rows = np.random.default_rng(CONFIG["arms"]["unmatched_raw"]["seed"]), []
    groups = defaultdict(list)
    for r in read_csv(MANIFESTS / "candidate_pool.csv"):
        if r["e08_zone"] in SIZES and not r["exclusion_reason"]:  # Only technical exclusions.
            groups[r["e08_zone"], r["source"]].append(r)
    paths = {r["id"]: r["path"] for r in read_csv(MANIFESTS / "common_voice_candidates.csv")}
    folder = next((ROOT / "data" / "raw" / "common_voice").glob("cv-corpus-*/tr/clips"))
    place = {"common_voice": lambda i: folder / os.path.basename(paths[i]), "alania": lambda i: ROOT / "data" / "raw" / "alania" / "clips" / f"{i}.flac",
             "mms": lambda i: ROOT / "data" / "raw" / "mms" / "clips" / f"{i}.wav"}
    for split, sizes in SIZES.items():
        for source, roles in (("common_voice", ("real_core", "real_swap")), ("alania", ("alania_core", "alania_replacement")), ("mms", ("mms",))):
            pool = sorted(groups[split, source], key=lambda r: r["sample_id"])
            order = iter(rng.permutation(len(pool)))
            for role in roles:
                for _ in range(sizes[role]):
                    r = pool[next(order)]
                    rows.append({"sample_id": r["sample_id"], "source": source, "split": split, "role": role, "label": int(source != "common_voice"), "speaker": r["speaker"],
                                 "text_group": r["text_group"], "pair_id": f"unmatched_{split}_{len(rows):05d}", "raw_file": place[source](r["sample_id"]).relative_to(ROOT).as_posix()})
    return rows


def make(job):
    """Write one clip of an arm. Settings depend on the arm only, never on the source."""
    arm, row = job
    shared, target = load_preprocessing(), AUDIO / arm / row["split"] / row["source"] / f"{row['sample_id']}.wav"
    extra = {}
    if arm == "lowpass":
        clean, rate = sf.read(str(ROOT / row["clean_file"]), dtype="float64")
        if sample_hash(clean, rate) != row["clean_hash"]:
            raise ValueError(f"changed clean clip {row['sample_id']}")
        s = CONFIG["arms"]["lowpass"]
        wave = distort.low_pass(clean, s["cutoff_hz"], s["transition_hz"], s["attenuation_db"])
        result = preprocess_waveform(wave, rate, {**shared, "trim": {"max_edge_seconds": len(wave) / rate}})  # Level rule only.
        samples, extra = result.samples, {"applied_gain_db": round(result.info["applied_gain_db"], 5), "peak_limited": result.info["peak_limited"]}
    else:
        path = codec_input(row["job"]) if arm == "margin0" else ROOT / row["raw_file"]
        wave, rate = sf.read(str(path), dtype="float64", always_2d=True)
        if arm == "margin0":
            result = preprocess_waveform(wave, rate, {**shared, "trim": {"max_edge_seconds": 0.0}})
            samples, extra = result.samples, {k: round(float(result.info[k]), 5) for k in ("trimmed_start_s", "trimmed_end_s", "original_duration")}
        else:
            r = shared["resampling"]
            samples = resample(wave.mean(axis=1), rate, 16000, r["passband"], r["stopband_attenuation_db"]).astype(np.float32)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"bad output {row['sample_id']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), samples, 16000, format="WAV", subtype="FLOAT")
    return {**{k: row[k] for k in FIELDS}, "audio_file": target.relative_to(ROOT).as_posix(), "input_audio_hash": sample_hash(samples, 16000), "seconds": round(len(samples) / 16000, 4), **extra}


def audio(arm):
    start = time.time()
    if arm == "distorted":  # Already on disk; only the manifest is written.
        base = {(r["source"], r["sample_id"]): r for r in sealed()}
        rows = [{**{k: base[r["source"], r["sample_id"]][k] for k in FIELDS}, "audio_file": r["output_file"], "input_audio_hash": r["output_audio_hash"], "seconds": r["processed_duration"],
                 "condition": r["condition"], "material_version": r["material_version"]} for r in read_csv(MANIFESTS / "robustness_v1.2.0.csv")]
    else:
        rows = unmatched() if arm == "unmatched_raw" else sealed()
        if arm == "margin0":
            jobs = {(j["source"], j["sample_id"]): j for j in load_jobs()}
            rows = [{**r, "job": jobs[r["source"], r["sample_id"]]} for r in rows]
        with ProcessPoolExecutor(WORKERS) as pool:
            rows = list(pool.map(make, [(arm, r) for r in rows], chunksize=16))
    write_csv(manifest(arm), rows)
    print(arm, len(rows), dict(Counter((r["split"], r["role"]) for r in rows)), f"{sum(float(r['seconds']) for r in rows) / 3600:.2f} h, {time.time() - start:.0f} s")


def load_arm(arm):
    rows = read_csv(manifest(arm))
    if {r["split"] for r in rows} != {"train", "validation"} or any(r["source"] == "xtts" for r in rows):
        raise SystemExit("only training and validation clips are allowed here")
    return rows


def features_of(row):
    samples, rate = sf.read(str(ROOT / row["audio_file"]), dtype="float32")
    if sample_hash(samples, rate) != row["input_audio_hash"]:
        raise ValueError(f"changed clip {row['sample_id']}")
    vector, log_mel, _ = extract(samples, rate, feature_config())
    if not (np.isfinite(vector).all() and np.isfinite(log_mel).all()):
        raise ValueError(f"non-finite feature {row['sample_id']}")
    return vector, log_mel, feature_hash(vector, log_mel)


def classical(arm):
    rows, folder, start = load_arm(arm), CACHE / arm, time.time()
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(features_of, rows, chunksize=16))
    np.save(folder / "vectors.npy", np.array([v for v, _, _ in found]))
    np.save(folder / "log_mel.npy", np.concatenate([m for _, m, _ in found]))
    np.save(folder / "offsets.npy", np.cumsum([0, *(len(m) for _, m, _ in found)]))
    (folder / "classical.json").write_text(json.dumps({"config_hash": feature_config()["config_hash"], "audio": [r["input_audio_hash"] for r in rows], "features": [h for _, _, h in found]}), encoding="utf-8")
    print(arm, len(rows), f"classical features, {time.time() - start:.0f} s, {sum(p.stat().st_size for p in folder.glob('*.npy')) / 1e9:.2f} GB")


def embed(arm):
    from extract_wavlm import extract as run
    from features import wavlm
    run(load_arm(arm), CACHE / arm / "wavlm", wavlm.load_config())


if __name__ == "__main__":
    csv.field_size_limit(1 << 24)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("audio", "classical", "wavlm"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    {"audio": audio, "classical": classical, "wavlm": embed}[args.stage](args.arm)
