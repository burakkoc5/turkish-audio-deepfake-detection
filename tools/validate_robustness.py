"""Independent checks and technical tables for the robustness material.

    robustness         parts, pairs, collections, files, SNR and levels
    pilot              the same checks for the pilot
    leading_silence    the E09b material

Reads audio and manifests only. No detector is loaded and no clip is scored.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import subprocess
import sys

import numpy as np
from scipy.stats import mannwhitneyu
import soundfile as sf

from build_leading_silence import SETTINGS as LEADING, onset_samples
from build_robustness import MANIFESTS, ROOT, collections, key, load_preprocessing, load_settings, make_plan, relative
from audio_prep.distort import active_level, rms_db
from data_common import read_csv, write_csv
from preprocess_dataset import sample_hash
from validate_svm import report

PARAMETERS = ("condition", "snr_db", "kbps", "noise_file", "noise_start", "room_file")
SOURCES = ("common_voice", "alania", "mms")


def rumble_share(samples, rate):
    """Share of the energy below 60 Hz, where speech has almost none."""
    power = np.abs(np.fft.rfft(samples)) ** 2
    return float(power[np.fft.rfftfreq(len(samples), 1 / rate) < 60].sum() / power.sum())


def inspect(row):
    """Read the finished file again; the SNR is recovered from it and the clean clip alone."""
    made, rate = sf.read(str(ROOT / row["output_file"]), dtype="float64")
    clean, _ = sf.read(str(ROOT / row["clean_file"]), dtype="float64")
    shared = load_preprocessing()
    found = {"key": key(row), "hash_ok": sample_hash(made, rate) == row["output_audio_hash"], "clean_ok": sample_hash(clean, rate) == row["clean_audio_hash"],
             "format_ok": rate == 16000 and made.ndim == 1 and bool(np.isfinite(made).all()), "length_ok": len(made) == len(clean), "peak": float(np.abs(made).max()),
             "level": active_level(made, shared["activity"]), "same_as_clean": sample_hash(made, rate) == row["clean_audio_hash"]}
    before, after = rumble_share(clean, rate), rumble_share(made, rate)
    found["rumble"] = row["condition"] != "noise" and after > 0.3 and after > 2 * before  # Vehicle noise may hold real rumble.
    if row["condition"] == "noise":
        found["final_snr"] = active_level(clean, shared["activity"]) - rms_db(made / 10 ** (float(row["applied_gain_db"]) / 20) - clean)
    return found


def content_hash(path):
    samples, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return hashlib.sha256(samples[:, 0].tobytes()).hexdigest()


def file_overlap(rows, column):
    """Audio content used in more than one part, whatever the file name."""
    used = defaultdict(set)
    for r in rows:
        if r.get(column):
            used[r[column]].add(r["split"])
    with ProcessPoolExecutor(6) as pool:
        hashes = dict(zip(used, pool.map(content_hash, [ROOT / f for f in used], chunksize=16)))
    parts = defaultdict(set)
    for name, splits in used.items():
        parts[hashes[name]] |= splits
    return sum(len(p) > 1 for p in parts.values())


def tables(rows, name):
    """Technical statistics per part, condition and source, and what one measurement separates."""
    table, separation = [], []
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["condition"], r["source"]].append(r)
    for (part, kind, source), own in sorted(groups.items()):
        line = {"split": part, "condition": kind, "source": source, "clips": len(own), "failed": sum(r["status"] != "pass" for r in own)}
        for metric in ("achieved_snr_db", "duration_change_ms", "delay_ms", "envelope_correlation", "level_change_db", "applied_gain_db", "active_rms_out_dbfs"):
            values = [float(r[metric]) for r in own if r.get(metric)]
            if values and metric != "achieved_snr_db":
                line.update({f"{metric}_{q}": round(float(v), 3) for q, v in zip(("min", "median", "max"), np.percentile(values, [0, 50, 100]))})
        line.update({"peak_limited": sum(r["peak_limited"] == "True" for r in own), "clips_with_samples_over_full_scale": sum(int(r["samples_over_full_scale"]) > 0 for r in own),
                     "low_envelope_correlation": sum(r["low_envelope_correlation"] == "True" for r in own), "mebibytes": round(sum(int(r["output_bytes"]) for r in own) / 2**20, 1)})
        table.append(line)
    for part, kind in sorted({(r["split"], r["condition"]) for r in rows}):
        for source in ("alania", "mms"):
            for metric in ("level_change_db", "applied_gain_db", "envelope_correlation"):
                a, b = ([float(r[metric]) for r in groups[part, kind, s]] for s in (source, "common_voice"))
                if a and b:
                    area = mannwhitneyu(a, b).statistic / len(a) / len(b)
                    separation.append({"split": part, "condition": kind, "metric": metric, "left": source, "right": "common_voice", "auc_either_direction": round(float(max(area, 1 - area)), 4)})
    write_csv(ROOT / "reports" / f"{name}_technical.csv", table)
    write_csv(ROOT / "reports" / f"{name}_separability.csv", separation)


def robustness(name):
    config, shared = load_settings(), load_preprocessing()
    rows, plan = read_csv(MANIFESTS / f"{name}.csv"), read_csv(MANIFESTS / "robustness_plan.csv")
    master = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "split_master.csv")}
    passed = [r for r in rows if r["status"] == "pass"]
    with ProcessPoolExecutor(6) as pool:
        found = list(pool.map(inspect, passed, chunksize=32))
    planned = {key(r): r for r in plan}
    clean = [r for r in read_csv(MANIFESTS / "processed_full.csv") if r["quality_control_status"] == "pass"]
    redrawn = make_plan(config, clean, collections(config))
    text = lambda r, fields: tuple(str(r.get(f, "")) for f in fields)  # noqa: E731
    shared_by_pair = defaultdict(set)
    for r in rows:
        shared_by_pair[r["split"], r["pair_id"], r["condition"]].add(text(r, PARAMETERS))
    kinds = {p: {r["condition"] for r in rows if r["split"] == p} for p in config["parts"]}
    codecs = set(config["codecs"])
    rooms = {p: {r["room"] for r in rows if r["split"] == p and r.get("room")} for p in config["parts"]}
    of_noise = [(f, float(planned[f["key"]]["snr_db"])) for f in found if "final_snr" in f]
    errors = [abs(f["final_snr"] - wanted) for f, wanted in of_noise]
    limit = 10 ** (shared["level"]["peak_limit_dbfs"] / 20) + 1e-4
    level_off = [f for f, r in zip(found, passed) if r["peak_limited"] == "False" and abs(f["level"] - shared["level"]["active_rms_dbfs"]) > 0.05]
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True)
    expected = len(plan) if name == "robustness" else len(rows)
    checks = [
        ("clips missing from the plan or the manifest", abs(expected - len(rows)) + sum(key(r) not in planned for r in rows)),
        ("failed clips", len(rows) - len(passed)),
        ("plan differs from a new draw with the same settings", sum(text(a, (*PARAMETERS, "sample_id")) != text(b, (*PARAMETERS, "sample_id")) for a, b in zip(plan, redrawn)) + abs(len(plan) - len(redrawn))),
        ("manifest parameters differ from the plan", sum(text(r, PARAMETERS) != text(planned[key(r)], PARAMETERS) for r in rows)),
        ("clips in another part than the sealed split", sum(master[r["source"], r["sample_id"]]["split"] != r["split"] or master[r["source"], r["sample_id"]]["pair_id"] != r["pair_id"] for r in rows)),
        ("pairs with unequal conditions or parameters", sum(len(v) > 1 for v in shared_by_pair.values())),
        ("pair sources that differ from the clean pair", sum({r["source"] for r in rows if (r["split"], r["pair_id"], r["condition"]) == k} != {r["source"] for r in clean if r["pair_id"] == k[1]} for k in list(shared_by_pair)[:300])),
        ("codecs in both training or validation and test", len((kinds["train"] | kinds["validation"]) & kinds["test"] & codecs)),
        ("noise recordings with the same audio in two parts", file_overlap(rows, "noise_file")),
        ("room responses with the same audio in two parts", file_overlap(rows, "room_file")),
        ("rooms in two parts", len(rooms["train"] & rooms["validation"]) + len((rooms["train"] | rooms["validation"]) & rooms["test"])),
        ("XTTS clips in the robustness material", sum(r["source"] == "xtts" for r in rows)),
        ("output hash, clean hash or format wrong", sum(not (f["hash_ok"] and f["clean_ok"] and f["format_ok"]) for f in found)),
        ("length differs from the clean clip", sum(not f["length_ok"] for f in found)),
        ("output identical to the clean clip", sum(f["same_as_clean"] for f in found)),
        ("excluded room responses in use", sum(any(x in r.get("room_file", "") for x in config["excluded_rooms"]) for r in rows)),
        ("peak above the limit", sum(f["peak"] > limit for f in found)),
        ("level differs from -20 dBFS without a peak limit", len(level_off)),
        ("SNR recovered from the finished file off by more than 0.1 dB", sum(e > config["quality"]["max_snr_error_db"] for e in errors)),
        ("split seal broken", int(seal.returncode != 0))]
    tables(passed, name)
    rumble = [f["key"] for f in found if f["rumble"]]
    print(f"clips turned mostly into rumble by a codec or room (reported, not removed): {len(rumble)}", *rumble[:12])
    print(f"largest SNR error in finished files: {max(errors):.5f} dB over {len(errors)} clips")
    report(checks, f"{name}_checks")


def leading():
    rows = read_csv(MANIFESTS / "leading_silence.csv")
    origin = {(r["source"], r["sample_id"]): r for n in ("processed_full", "processed_xtts") for r in read_csv(MANIFESTS / f"{n}.csv")}
    wrong_cut = changed_rest = changed_clean = risk = too_long = 0
    pairs = defaultdict(set)
    for r in rows:
        source = origin[r["source"], r["sample_id"]]
        clean, rate = sf.read(str(ROOT / r["clean_file"]), dtype="float32")
        made, _ = sf.read(str(ROOT / r["output_file"]), dtype="float32")
        start = onset_samples(source, rate)
        changed_clean += sample_hash(clean, rate) != source["output_audio_hash"]
        wrong_cut += start != round(float(r["removed_s"]) * rate)
        changed_rest += not np.array_equal(made, clean[start:])
        too_long += start > 0.1 * rate + 1
        risk += r["onset_risk"] == "True"
        pairs[r["pair_id"]].add(r["source"])
    report([("clips other than 400 per source", sum(abs(sum(r["source"] == s for r in rows) - 400) for s in ("common_voice", "alania", "xtts"))),
            ("pairs without all three sources", sum(len(v) != 3 for v in pairs.values())),
            ("clean files changed since preprocessing 1.0.0", changed_clean),
            ("cut differs from the stored onset", wrong_cut),
            ("samples after the onset changed", changed_rest),
            ("more than 0.1 s removed", too_long),
            ("possible speech in the removed part", risk),
            ("protocol version other than 1.1.0", int(LEADING["version"] != "1.1.0"))], "leading_silence_checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("robustness", "pilot", "leading_silence"))
    stage = parser.parse_args().stage
    leading() if stage == "leading_silence" else robustness("robustness" if stage == "robustness" else "robustness_pilot")
