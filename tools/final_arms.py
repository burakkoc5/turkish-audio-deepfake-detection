"""Audio and feature caches of the final test arms (configs/final_evaluation.yaml).

    audio            derive the planned E07, E08 and E09 test audio and write one manifest per arm
    classical ARM    282-value vectors and log-Mel matrices, with the unchanged feature code
    wavlm ARM        frozen WavLM embeddings, one clip at a time, with the unchanged code

No detector is loaded here. Clips and rules come from the sealed split and the earlier phases.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import yaml

import build_arms
from build_arms import FIELDS, MANIFESTS, ROOT, WORKERS, features_of
from data_common import read_csv, write_csv
from features import load_config as feature_config
from preprocess_dataset import load_jobs

CONFIG = yaml.safe_load((ROOT / "configs" / "final_evaluation.yaml").read_text(encoding="utf-8"))
ARMS = tuple(CONFIG["arms"])
CACHE = ROOT / "data" / "features" / f"final_v{CONFIG['version']}"
DERIVED = ("lowpass", "margin0", "matched_raw")


def manifest(arm):
    return MANIFESTS / f"final_{arm}.csv"


def base_rows():
    """The 1100 sealed test clips and the 400 XTTS clips, in one row format."""
    clean = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv")}
    test = [r for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test"]
    rows = []
    for r in test:
        p = clean[r["source"], r["sample_id"]]
        rows.append({**{k: r[k] for k in FIELDS}, "label": int(r["label"] == "synthetic"), "raw_file": r["file"], "clean_file": p["output_file"], "clean_hash": p["output_audio_hash"]})
    text = {(r["source"], r["sample_id"]): r["text_group"] for r in test}
    for p in read_csv(MANIFESTS / "processed_xtts.csv"):
        rows.append({"sample_id": p["sample_id"], "source": "xtts", "split": "test", "role": "xtts", "label": 1, "speaker": p["voice_id"], "text_group": text["alania", p["paired_alania_id"]],
                     "pair_id": p["pair_id"], "raw_file": p["file"], "clean_file": p["output_file"], "clean_hash": p["output_audio_hash"]})
    return rows


def audio():
    rows = base_rows()
    known = {(r["source"], r["sample_id"]): r for r in rows}
    keep = lambda r, file, digest, **extra: {**{k: r[k] for k in FIELDS}, "audio_file": file, "input_audio_hash": digest, **extra}  # noqa: E731
    write_csv(manifest("clean"), [keep(r, r["clean_file"], r["clean_hash"]) for r in rows])
    material = [r for r in read_csv(MANIFESTS / "robustness.csv") if r["split"] == "test"]
    for arm in ("g711", "gsm", "noise", "reverb"):
        write_csv(manifest(arm), [keep(known[m["source"], m["sample_id"]], m["output_file"], m["output_audio_hash"], snr_db=m["snr_db"]) for m in material if m["condition"] == arm])
    write_csv(manifest("onset"), [keep(known[m["source"], m["sample_id"]], m["output_file"], m["output_audio_hash"]) for m in read_csv(MANIFESTS / "leading_silence.csv")])
    jobs = {(j["source"], j["sample_id"]): j for j in load_jobs()}
    sealed = [{**r, "job": jobs[r["source"], r["sample_id"]]} for r in rows if r["source"] != "xtts"]
    for arm in DERIVED:
        start = time.time()
        with ProcessPoolExecutor(WORKERS) as pool:
            made = list(pool.map(build_arms.make, [(arm, r) for r in sealed], chunksize=16))
        write_csv(manifest(arm), made)
        print(arm, len(made), f"{time.time() - start:.0f} s", flush=True)
    for arm in ARMS:
        print(arm, dict(Counter((r["source"], r["role"]) for r in read_csv(manifest(arm)))))


def load_arm(arm):
    rows = read_csv(manifest(arm))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def classical(arm):
    rows, folder, start = load_arm(arm), CACHE / arm, time.time()
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(features_of, rows, chunksize=16))
    np.save(folder / "vectors.npy", np.array([v for v, _, _ in found]))
    np.save(folder / "log_mel.npy", np.concatenate([m for _, m, _ in found]))
    np.save(folder / "offsets.npy", np.cumsum([0, *(len(m) for _, m, _ in found)]))
    (folder / "classical.json").write_text(json.dumps({"config_hash": feature_config()["config_hash"], "audio": [r["input_audio_hash"] for r in rows], "features": [h for _, _, h in found]}), encoding="utf-8")
    print(arm, len(rows), f"classical features, {time.time() - start:.0f} s", flush=True)


def embed(arm):
    from extract_wavlm import extract
    from features import wavlm
    extract(load_arm(arm), CACHE / arm / "wavlm", wavlm.load_config())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("audio", "classical", "wavlm"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.stage == "audio":
        audio()
    else:
        for name in [args.arm] if args.arm else ARMS:
            {"classical": classical, "wavlm": embed}[args.stage](name)
