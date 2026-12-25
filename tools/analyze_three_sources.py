"""Common Voice, Alania and MMS-TTS compared, and matching capacity v2.

Reuses the measurements of analyze_datasets.py and definitions. Writes aggregate results only.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import statistics

import numpy as np

import analyze_datasets as base
from data_common import band_share_db, describe, read_csv, write_csv
import matching_simulation as sim

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS, REPORTS, FIGURES = base.MANIFESTS, base.REPORTS, base.FIGURES
BAND_SAMPLE = 2_000
TRIALS = 10
METRICS = ("duration", "trimmed_duration", "text_chars", "text_words", "chars_per_s",
           "chars_per_trimmed_s", "chars_per_active_s_40db", "chars_per_active_s_30db", "rms_dbfs",
           "peak_dbfs", "leading_silence_s_40db", "trailing_silence_s_40db", "edge_silence_s_40db",
           "active_speech_s_40db", "bandwidth_hz", "rolloff99_hz", "band_6500_8000_db")
COLORS = {"common_voice": ("#257de0", "Common Voice (real)"),
          "alania": ("#f47230", "Alania (synthetic)"), "mms": ("#00b894", "MMS-TTS (synthetic)")}


def load_mms():
    rows = read_csv(MANIFESTS / "mms_candidates.csv")
    for row in rows:
        row["audio"] = str(ROOT / "data" / "raw" / "mms" / row["file"])
        row["id"], row["speaker"], row["component"] = row["sample_id"], "mms_tur_voice", "mms"
        row["qc_pass"] = row["quality_control_status"] == "pass"
    rows = [r for r in rows if Path(r["audio"]).exists() and r["duration"]]
    for row in rows:
        row["duration"] = float(row["duration"])
        row["text_chars"] = len(row["normalized_text"])
        row["text_words"] = len(row["normalized_text"].split())
        row["chars_per_s"] = row["text_chars"] / row["duration"]
    return rows


def add_band(rows):
    sample = random.Random(base.SEED).sample(rows, min(BAND_SAMPLE, len(rows)))
    with ProcessPoolExecutor(base.WORKERS) as pool:
        for row, value in zip(sample, pool.map(band_share_db, [r["audio"] for r in sample], chunksize=50)):
            row["band_6500_8000_db"] = value


def mms_summary(rows):
    table = base.summarise("mms_tts_tur", rows, {"audio_all": rows})
    log = read_csv(MANIFESTS / "mms_candidates.csv")
    extra = {"requested_clips": len(log), "quality_control_pass": sum(r["quality_control_status"] == "pass" for r in log)}
    for reason, count in Counter(r["exclusion_reason"] for r in log if r["exclusion_reason"]).items():
        extra[f"excluded: {reason}"] = count
    seconds = [float(r["generation_time"]) for r in log if r["generation_time"]]
    extra["total_generation_time_s"] = round(sum(seconds), 1)
    extra["real_time_factor_total"] = round(sum(seconds) / sum(r["duration"] for r in rows), 4)
    table += [{"dataset": "mms_tts_tur", "sample": "all_requested", "metric": k, "value": v}
              for k, v in extra.items()]
    table.append({"dataset": "mms_tts_tur", "sample": "all_requested", "metric": "generation_time_s",
                  **describe(seconds)})
    return table


def comparison(sources):
    table = []
    for metric in METRICS:
        row = {"metric": metric}
        data = {name: base.values(rows, metric) for name, rows in sources.items()}
        for name, values in data.items():
            row.update({f"{name}_{k}": v for k, v in describe(values).items()})
        names = list(sources)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                row[f"ks_{a}_vs_{b}"], row[f"smd_{a}_minus_{b}"] = base.distance(data[a], data[b])
        table.append(row)
    return table


def capacity(real, alania, mms):
    ideas = {
        "A planned mix": ({"train": (3000, 1000), "validation": (400, 100), "test": (400, 100)}, alania),
        "B without MMS, same total size": ({"train": (4000, 0), "validation": (500, 0), "test": (500, 0)}, alania),
        "C without MMS, Alania part of A only": ({"train": (3000, 0), "validation": (400, 0), "test": (400, 0)}, alania),
        "D": ({"train": (4000, 0), "validation": (500, 0), "test": (500, 0)}, None)}
    everything = scanned()
    ideas["D as B, hypothetical: all scanned Alania rows"] = (ideas.pop("D")[0], everything)
    owned = {r["normalized_text"] for r in alania}
    extra = [r for r in everything if r["normalized_text"] not in owned and 20 <= r["text_chars"] <= 109]
    random.Random(base.SEED).shuffle(extra)
    for count in (500, 1000, 2000):
        ideas[f"E as B, hypothetical: {count} more Alania clips of 20-109 characters"] = (
            ideas["B without MMS, same total size"][0], alania + extra[:count])
    table, examples = [], {}
    for name, (sizes, pool) in ideas.items():
        fakes = {"alania": pool}
        if any(m for _, m in sizes.values()):
            fakes["mms"] = mms
        targets = {p: {"alania": a, **({"mms": m} if m else {})} for p, (a, m) in sizes.items()}
        results = []
        for number in range(TRIALS):
            result = sim.trial(real, fakes, targets, base.SEED + number)
            sim.check(result)
            results.append(result)
        examples[name] = results[0]
        reached = [all(len(r[p][s]) == n for p in targets for s, n in targets[p].items()) for r in results]
        for part in ("train", "validation", "test"):
            for source in ("real", *fakes):
                goal = sum(targets[part].values()) if source == "real" else targets[part][source]
                found = [len(r[part][source]) for r in results]
                table.append({
                    "scenario": name, "part": part, "source": source, "target": goal,
                    "found_min": min(found), "found_median": statistics.median(found),
                    "found_max": max(found), "shortfall_worst": goal - min(found),
                    "speakers_min": min(len({x["speaker"] for x in r[part][source]}) for r in results),
                    "trials": TRIALS, "trials_reaching_all_targets": sum(reached)})
    return table, examples


def scanned():
    known = {r["normalized_text"]: r["text_group"] for r in read_csv(MANIFESTS / "text_groups.csv")}
    rows = base.scanned_rows()
    for row in rows:  # Exact text identity only for rows that were never downloaded.
        row["text_group"] = known.get(row["normalized_text"], row["normalized_text"])
    return rows


def balance(example):
    """Standardised mean differences left in the training part of one simulated trial."""
    table = []
    for name, result in example.items():
        part = result["train"]
        fakes = [r for k, v in part.items() if k != "real" for r in v]
        if "hypothetical" in name:
            continue
        for metric in ("trimmed_duration", "text_chars", "chars_per_active_s_40db", "rms_dbfs", "bandwidth_hz"):
            ks, smd = base.distance(base.values(part["real"], metric), base.values(fakes, metric))
            table.append({"scenario": name, "metric": metric, "ks": ks, "smd": smd})
    return table


def draw(sources):
    plt = base.setup_plots()
    FIGURES.mkdir(parents=True, exist_ok=True)

    def series(key, scale=1):
        return [(base.values(rows, key) * scale, *COLORS[name]) for name, rows in sources.items()]

    for name, key, bins, label, scale in (
            ("trimmed_duration", "trimmed_duration", np.arange(0, 15.5, 0.5), "Trimmed duration (s)", 1),
            ("text_length", "text_chars", np.arange(0, 205, 5), "Spoken text length (characters)", 1),
            ("active_speaking_rate", "chars_per_active_s_40db", np.arange(0, 31, 1), "Characters per second of active speech", 1),
            ("rms", "rms_dbfs", np.arange(-45, -9, 1), "Clip RMS level (dBFS)", 1),
            ("peak", "peak_dbfs", np.arange(-25, 3, 1), "Peak level (dBFS)", 1),
            ("edge_silence", "edge_silence_s_40db", np.arange(0, 2.6, 0.1), "Leading plus trailing silence (s)", 1),
            ("bandwidth", "bandwidth_hz", np.arange(0, 24.5, 0.5), "Estimated bandwidth at the native rate (kHz)", 1e-3),
            ("band_6500_8000", "band_6500_8000_db", np.arange(-60, 1, 2), "Level of 6.5-8 kHz relative to 0-8 kHz (dB)", 1)):
        figure, axis = plt.subplots(figsize=(5.8, 3.9))
        base.histogram(axis, series(key, scale), bins, label)
        figure.savefig(FIGURES / f"three_source_{name}.png")
        plt.close(figure)


def main():
    real, alania = base.load()
    mms = load_mms()
    base.add_measurements(real, MANIFESTS / "common_voice_audio.csv")
    base.add_measurements(alania, MANIFESTS / "alania_audio.csv")
    base.add_measurements(mms, MANIFESTS / "mms_audio.csv")
    groups = {r["normalized_text"]: r["text_group"] for r in read_csv(MANIFESTS / "text_groups.csv")}
    for row in real + alania + mms:
        row["text_group"] = groups[row["normalized_text"]]
    write_csv(REPORTS / "mms_summary.csv", mms_summary(mms))
    good = [r for r in mms if r["qc_pass"] and r["readable"] and r["usable"]]
    sources = {"common_voice": real, "alania": [r for r in alania if r["component"] == "natural"], "mms": good}
    for rows in sources.values():
        add_band(rows)
    table = comparison(sources)
    write_csv(REPORTS / "three_source_comparison.csv", table)
    results, examples = capacity([r for r in real if r["usable"]], [r for r in alania if r["usable"]], good)
    write_csv(REPORTS / "matching_capacity_v2.csv", results)
    left = balance(examples)
    write_csv(REPORTS / "matching_balance_v2.csv", left)
    draw(sources)
    print("mms usable", len(good), "of", len(mms))
    for r in table:
        print(r["metric"], "| med", r["common_voice_median"], r["alania_median"], r["mms_median"],
              "| mms p5-p95", r["mms_p5"], r["mms_p95"], "| KS", r["ks_common_voice_vs_alania"],
              r["ks_common_voice_vs_mms"], r["ks_alania_vs_mms"])
    for r in results:
        print(*(r[k] for k in ("scenario", "part", "source", "target", "found_min", "found_median",
                               "speakers_min", "trials_reaching_all_targets")), sep=" | ")
    for r in left:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
