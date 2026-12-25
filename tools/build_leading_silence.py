"""E09b: test clips without leading silence (configs/leading_silence.yaml).

Everything before the first active frame stored by preprocessing 1.0.0 is removed. The activity
rule is not run again: on a trimmed file it would shift and cut accepted speech.
The files of preprocessing 1.0.0 are only read. No model is loaded and no clip is scored.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, mannwhitneyu
import soundfile as sf
import yaml

from build_robustness import MANIFESTS, ROOT, relative
from audio_prep.preprocess import frame_levels
from data_common import measure, read_csv, write_csv
from preprocess_dataset import sample_hash

SETTINGS = yaml.safe_load((ROOT / "configs" / "leading_silence.yaml").read_text(encoding="utf-8"))
OUTPUT = ROOT / "data" / "processed" / f"leading_silence_v{SETTINGS['version']}"
METRICS = ("leading_silence_s_40db", "trailing_silence_s_40db", "measured_duration_s", "active_speech_s_40db", "rms_dbfs", "bandwidth_hz")
SOURCES = ("common_voice", "alania", "xtts")


def onset_samples(row, rate):
    """Samples before the speech onset that preprocessing 1.0.0 stored for this clip."""
    return round((float(row["speech_start_s"]) - float(row["trimmed_start_s"])) * rate)


def onset_risk(samples, rate, start, rule):
    """Longest run of frames in the removed part that could be speech, by a rule of its own."""
    levels, hop = frame_levels(samples, rate, 0.01)
    limit = max(levels.max() + rule["above_peak_db"], np.percentile(levels, 10) + rule["above_noise_db"])
    best = run = 0
    for loud in levels[:start // hop] > limit:
        run = run + 1 if loud else 0
        best = max(best, run)
    return best


def process(row):
    source = ROOT / row["output_file"]
    samples, rate = sf.read(str(source), dtype="float32")
    if sample_hash(samples, rate) != row["output_audio_hash"]:
        raise ValueError(f"changed input: {row['sample_id']}")
    start = onset_samples(row, rate)
    kept = samples[start:]
    target = OUTPUT / row["source"] / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), kept, rate, format="WAV", subtype="FLOAT")
    run = onset_risk(samples.astype(np.float64), rate, start, SETTINGS["onset_check"])
    before, after = measure(source), measure(target)
    return {"sample_id": row["sample_id"], "source": row["source"], "pair_id": row["pair_id"], "removed_s": start / rate, "onset_run_frames": run,
            "onset_risk": run >= SETTINGS["onset_check"]["min_frames"], **{f"before_{m}": before[m] for m in METRICS}, **{f"after_{m}": after[m] for m in METRICS},
            "clean_file": row["output_file"], "clean_audio_hash": row["output_audio_hash"], "output_file": relative(target), "output_audio_hash": sample_hash(kept, rate)}


def main():
    xtts = read_csv(MANIFESTS / "processed_xtts.csv")
    wanted = {r["paired_real_id"] for r in xtts} | {r["paired_alania_id"] for r in xtts}
    rows = [r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] == "test" and r["sample_id"] in wanted and r["source"] != "mms"] + xtts
    if len(rows) != 1200:
        raise SystemExit(f"expected 1200 clips, found {len(rows)}")
    with ProcessPoolExecutor(6) as pool:
        made = list(pool.map(process, rows, chunksize=16))
    write_csv(MANIFESTS / "leading_silence.csv", made)
    summary, separation = [], []
    for source in SOURCES:
        own = [r for r in made if r["source"] == source]
        column = lambda name: np.array([float(r[name]) for r in own])  # noqa: E731
        line = {"source": source, "clips": len(own), "clips_changed": int((column("removed_s") > 0).sum()), "onset_risk_clips": sum(r["onset_risk"] for r in own)}
        for name, values in (("removed", column("removed_s")), ("leading_before", column("before_leading_silence_s_40db")), ("leading_after", column("after_leading_silence_s_40db"))):
            line.update({f"{name}_{q}_s": round(float(v), 4) for q, v in zip(("p5", "median", "p95", "max"), np.percentile(values, [5, 50, 95, 100]))})
        summary.append(line)
        print(line)
    for stage in ("before", "after"):
        for metric in METRICS:
            for left, right in (("xtts", "common_voice"), ("alania", "common_voice"), ("xtts", "alania")):
                a, b = ([float(r[f"{stage}_{metric}"]) for r in made if r["source"] == s] for s in (left, right))
                area = mannwhitneyu(a, b).statistic / len(a) / len(b)
                separation.append({"stage": stage, "metric": metric, "left": left, "right": right, "auc_either_direction": round(float(max(area, 1 - area)), 4), "ks": round(float(ks_2samp(a, b).statistic), 4)})
    write_csv(ROOT / "reports" / "leading_silence_summary.csv", summary)
    write_csv(ROOT / "reports" / "leading_silence_separability.csv", separation)


if __name__ == "__main__":
    main()
