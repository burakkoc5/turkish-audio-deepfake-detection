"""Robustness material for E05 and the later augmentation training.

    plan     fixed parameters for every clip, drawn per pair (no audio is written)
    pilot    40 pairs per part, for checks and cost
    build    all planned clips; resumable

Input: clean clips after preprocessing 1.0.0. Output: distorted clips with the same bounds
and the level rule of the same preprocessing.
No model is loaded and no clip is scored.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_prep import distort, load_config as load_preprocessing, preprocess_waveform  # noqa: E402
from audio_prep.codec_history import find_ffmpeg  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402
from preprocess_dataset import sample_hash  # noqa: E402

CONFIG = ROOT / "configs" / "robustness.yaml"
RAW = ROOT / "data" / "raw" / "robustness"
MANIFESTS = ROOT / "data" / "manifests"
SLR = RAW / "slr28" / "RIRS_NOISES"
WORKERS = 6
PILOT_PAIRS = 40


def load_settings():
    text = CONFIG.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    config["fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return config


def generator(config, part, purpose, pair):
    text = f"robustness|{config['version']}|{part}|{purpose}|{pair}"
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def room_of(path):
    """Unit that must stay inside one part: a simulated room or one measured response file."""
    return f"{path.parents[1].name}/{path.parent.name}" if "simulated_rirs" in path.parts else path.stem


def hold_out(names, share, config):
    """Validation share of the names, by fixed seed."""
    order = generator(config, "files", "holdout", len(names)).permutation(sorted(names))
    return set(order[:round(share * len(order))])


def collections(config):
    """Files per part. Validation noise files and rooms are never used in training."""
    noises = sorted((SLR / "pointsource_noises").glob("*.wav"))
    simulated = sorted((SLR / "simulated_rirs").glob("*/*/*.wav"))
    measured = sorted(p for p in (SLR / "real_rirs_isotropic_noises").glob("*.wav") if "noise" not in p.stem.lower() and not any(x in p.stem for x in config["excluded_rooms"]))
    demand = sorted((RAW / "demand").glob("*/ch01.wav"))
    share = config["validation_share_of_files"]
    held_noise, held_rooms = hold_out([p.name for p in noises], share, config), hold_out({room_of(p) for p in simulated}, share, config)
    found = {"train": {"noise": [p for p in noises if p.name not in held_noise], "rooms": [p for p in simulated if room_of(p) not in held_rooms]},
             "validation": {"noise": [p for p in noises if p.name in held_noise], "rooms": [p for p in simulated if room_of(p) in held_rooms]},
             "test": {"noise": demand, "rooms": measured}}
    if not all(files for part in found.values() for files in part.values()):
        raise SystemExit("a noise or room collection is missing")
    return found


@lru_cache(maxsize=24)
def read_mono(name):
    samples, rate = sf.read(str(ROOT / name), dtype="float64", always_2d=True)
    if rate != distort.RATE:
        raise ValueError(f"unexpected rate {rate}: {name}")
    return samples[:, 0]


def draw_noise(config, part, pair, files, lengths):
    """One recording and start for the pair; redrawn if it is too quiet for any clip of the pair."""
    rng, limit = generator(config, part, "noise", pair), config["noise"]["min_segment_rms_dbfs"]
    for attempt in range(50):
        path = files[rng.integers(len(files))]
        noise = read_mono(relative(path))
        start = int(rng.integers(max(len(noise) - max(lengths), 0) + 1))
        if min(distort.rms_db(distort.take_segment(noise, start, n)) for n in lengths) >= limit:
            return {"noise_file": relative(path), "noise_start": start, "noise_redraws": attempt}
    raise SystemExit(f"no usable noise segment for {pair}")


def make_plan(config, rows, files):
    """Balanced conditions and levels per part; pairs with an MMS clip are balanced separately."""
    clips = defaultdict(list)
    for r in rows:
        clips[r["split"], r["pair_id"]].append(r)
    plan = []
    for part, settings in config["parts"].items():
        kinds = settings["conditions"]
        groups = defaultdict(list)
        for (split, pair), members in clips.items():
            if split == part:
                groups[any(m["source"] == "mms" for m in members)].append(pair)
        counter = defaultdict(int)
        for mixed, pairs in sorted(groups.items()):
            for index, pair in enumerate(generator(config, part, "order", mixed).permutation(sorted(pairs))):
                members = clips[part, pair]
                chosen = list(kinds) if settings["each_clip"] == "all" else [list(kinds)[index % len(kinds)]]
                for kind in chosen:
                    levels = config["snr_db"] if kind == "noise" else kinds[kind]
                    fixed = {"condition": kind}
                    if levels:
                        fixed["snr_db" if kind == "noise" else "kbps"] = levels[counter[mixed, kind] % len(levels)]
                    counter[mixed, kind] += 1
                    if kind == "noise":
                        fixed.update(draw_noise(config, part, pair, files[part]["noise"], [sf.info(str(ROOT / m["output_file"])).frames for m in members]))
                    if kind == "reverb":
                        rooms = files[part]["rooms"]
                        path = rooms[generator(config, part, "room", pair).integers(len(rooms))]
                        fixed.update({"room_file": relative(path), "room": room_of(path)})
                    plan += [{"sample_id": m["sample_id"], "source": m["source"], "split": part, "role": m["role"], "pair_id": pair, "clean_file": m["output_file"],
                              "clean_audio_hash": m["output_audio_hash"], **fixed} for m in members]
    return plan


def output_path(row, config):
    return ROOT / "data" / "processed" / f"robustness_v{config['version']}" / row["split"] / row["condition"] / row["source"] / f"{row['sample_id']}.wav"


def process(row, room=None, target=None):
    """Distort one clean clip, run the shared preprocessing and measure what changed.

    `room` may filter the aligned room response and `target` the output file (material 1.2.0).
    """
    begin, config, shared = time.perf_counter(), load_settings(), load_preprocessing()
    record, target, kind = dict(row), target or output_path(row, config), row["condition"]
    record.update({"robustness_fingerprint": config["fingerprint"], "preprocessing_fingerprint": shared["fingerprint"]})
    try:
        clean, rate = sf.read(str(ROOT / row["clean_file"]), dtype="float64")
        if rate != distort.RATE or sample_hash(clean, rate) != row["clean_audio_hash"]:
            raise ValueError("the clean clip does not match its manifest")
        size = over = 0
        snr = ""
        if kind == "noise":
            segment = distort.take_segment(read_mono(row["noise_file"]), int(row["noise_start"]), len(clean))
            wave, snr = distort.add_noise(clean, segment, float(row["snr_db"]), shared["activity"])
        elif kind == "reverb":
            wave = distort.add_room(clean, read_mono(row["room_file"]), room)
        else:
            wave, size, over = distort.through_codec(clean, config["codecs"][kind], row["kbps"], find_ffmpeg(), shared["resampling"])
        raw_length = len(wave)
        delay, match = distort.envelope_match(clean, wave)
        if size:
            wave = distort.align(wave, config["codecs"][kind]["delay_samples"], len(clean))
        before, after = distort.active_level(clean, shared["activity"]), distort.active_level(wave, shared["activity"])
        result = preprocess_waveform(wave, rate, {**shared, "trim": {"max_edge_seconds": len(wave) / rate}})  # Level rule only.
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".part")
        sf.write(str(temporary), result.samples, rate, format="WAV", subtype="FLOAT")
        temporary.replace(target)
        info, quality = result.info, config["quality"]
        change = (raw_length - len(clean)) / rate
        reasons = [name for name, bad in (
            ("non_finite", not np.isfinite(result.samples).all()),
            ("length_differs", len(result.samples) != len(clean)),
            ("duration_change", abs(change) > quality["max_duration_change_seconds"]),
            ("too_quiet", after < quality["min_active_dbfs"]),
            ("snr_error", kind == "noise" and abs(snr - float(row["snr_db"])) > quality["max_snr_error_db"]),
            ("too_short", info["processed_duration"] < shared["quality"]["min_processed_seconds"]),
            ("peak_above_limit", np.abs(result.samples).max() > 10 ** (shared["level"]["peak_limit_dbfs"] / 20) + 1e-4)) if bad]
        record.update({"achieved_snr_db": round(snr, 4) if snr != "" else "", "clean_duration_s": round(len(clean) / rate, 5), "duration_change_ms": round(change * 1000, 3),
                       "delay_ms": round(delay, 3), "envelope_correlation": round(match, 4), "clean_active_dbfs": round(before, 3), "level_change_db": round(after - before, 3),
                       "samples_over_full_scale": over + (0 if size else int((np.abs(wave) >= 1).sum())), "encoded_bytes": size or "",
                       "low_envelope_correlation": match < quality["report_envelope_correlation_below"],
                       **{k: round(v, 5) if isinstance(v, float) else v for k, v in info.items() if k in ("processed_duration", "applied_gain_db", "peak_limited", "active_rms_out_dbfs")},
                       "output_file": relative(target), "output_audio_hash": sample_hash(result.samples, rate), "output_bytes": target.stat().st_size,
                       "status": "fail" if reasons else "pass", "failure_reason": ";".join(reasons)})
    except Exception as error:  # A failed clip stays in the manifest with its reason.
        record.update({"status": "fail", "failure_reason": f"{type(error).__name__}: {error}"[:200]})
    record["cpu_seconds"] = round(time.perf_counter() - begin, 4)
    return record


def key(row):
    return row["split"], row["condition"], row["source"], row["sample_id"]


def reusable(record, row, config):
    """A finished clip is kept only if its whole plan row and the settings are unchanged."""
    return (record["status"] == "pass" and record["robustness_fingerprint"] == config["fingerprint"] and output_path(row, config).exists()
            and all(str(record.get(k, "")) == str(row[k]) for k in row))


def build(plan, name):
    config = load_settings()
    path = MANIFESTS / f"{name}.csv"
    done = {key(r): r for r in read_csv(path)} if path.exists() else {}
    todo = [r for r in plan if key(r) not in done or not reusable(done[key(r)], r, config)]
    print(f"done before: {len(plan) - len(todo)}, to process: {len(todo)}", flush=True)
    begin = time.time()
    if todo:
        with ProcessPoolExecutor(WORKERS) as pool:
            for record in pool.map(process, todo, chunksize=16):
                done[key(record)] = record
        write_csv(path, [done[key(r)] for r in plan])
    rows, wall = [done[key(r)] for r in plan], time.time() - begin
    failed = [r for r in rows if r["status"] != "pass"]
    print(f"{len(rows)} clips, {len(failed)} failed, {wall:.0f} s wall time, {sum(int(r.get('output_bytes') or 0) for r in rows) / 2**20:.0f} MiB")
    for r in failed[:20]:
        print("FAILED", *key(r), r["failure_reason"])
    if todo:
        cost = {"clips": len(todo), "wall_seconds": round(wall, 1), "workers": WORKERS, "worker_seconds_per_clip": round(sum(float(done[key(r)]["cpu_seconds"]) for r in todo) / len(todo), 4)}
        (ROOT / "reports" / f"{name}_cost.json").write_text(json.dumps(cost, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("plan", "pilot", "build"))
    stage, config, target = parser.parse_args().stage, load_settings(), MANIFESTS / "robustness_plan.csv"
    if stage == "plan":
        rows = [r for r in read_csv(MANIFESTS / "processed_full.csv") if r["quality_control_status"] == "pass"]
        files = collections(config)
        plan = make_plan(config, rows, files)
        write_csv(target, plan)
        print(len(plan), "planned clips;", {p: {k: len(v) for k, v in c.items()} for p, c in files.items()})
        return
    plan = read_csv(target)
    if stage == "pilot":
        chosen = set()
        for part in config["parts"]:
            pairs = sorted({r["pair_id"] for r in plan if r["split"] == part})
            chosen |= set(generator(config, part, "pilot", 0).permutation(pairs)[:PILOT_PAIRS])
        plan = [r for r in plan if r["pair_id"] in chosen]
    build(plan, "robustness_pilot" if stage == "pilot" else "robustness")


if __name__ == "__main__":
    main()
