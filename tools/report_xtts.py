"""Technical summary of the finished XTTS production. Run in the main environment.

Counts, cost against the pilot estimate, technical quality before and after preprocessing, edge
silence next to the paired real and Alania clips. No detector is loaded and no score is computed.
"""
from concurrent.futures import ProcessPoolExecutor
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp, mannwhitneyu

from data_common import read_csv, write_csv
from preprocess_dataset import load_config as load_preprocessing
from validate_preprocessing import METRICS, inspect
from xtts_common import MANIFEST, MANIFESTS, RAW, REPORTS

QUANTILES = (0, 5, 25, 50, 75, 95, 100)
SHOWN = [m for m in METRICS if "chars" not in m]
COLORS = {"common_voice": ("#257de0", "Common Voice (real)", "-"), "alania": ("#f47230", "Alania (synthetic, known)", "--"), "xtts": ("#7b4fd6", "XTTS-v2 (synthetic, unseen)", "-")}


def cost(made, tries):
    sessions = [json.loads(x) for x in (RAW / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    pilot = {r["measure"]: r["value"] for name in ("xtts_pilot_summary", "xtts_production_estimate") for r in read_csv(REPORTS / f"{name}.csv")}
    spoken = [t for t in tries if t["generation_time"]]
    seconds, audio = (sum(float(t[k]) for t in spoken) for k in ("generation_time", "audio_duration"))
    times = [float(t["generation_time"]) for t in spoken]
    size = sum(p.stat().st_size for p in (RAW / "clips").glob("*.wav"))
    passed = [r for r in made if r["qc_status"] == "pass"]
    rows = [
        ("planned_clips", pilot["planned_clips"], len(made)), ("passed", "", len(passed)), ("passed_first_attempt", "", sum(r["retry_count"] == "0" for r in passed)),
        ("passed_after_retry", "", sum(r["retry_count"] != "0" for r in passed)), ("failed_all_attempts", "", len(made) - len(passed)), ("attempts", "", len(tries)),
        ("attempts_per_clip", pilot["pilot_attempts_per_clip"], round(len(tries) / len(made), 3)), ("sessions", "", len(sessions)), ("clips_in_completed_sessions", "", sum(s["clips"] for s in sessions)),
        ("generation_wall_minutes", pilot["minutes_one_process_pilot_retry_rate"], round(sum(s["generation_wall_s"] for s in sessions) / 60, 1)), ("model_load_s", pilot["model_load_s"], sessions[0]["load_s"]),
        ("mean_generation_s", pilot["mean_generation_s"], round(float(np.mean(times)), 2)), ("median_generation_s", pilot["median_generation_s"], round(float(np.median(times)), 2)), ("max_generation_s", pilot["max_generation_s"], max(times)),
        ("real_time_factor", pilot["real_time_factor"], round(seconds / audio, 3)), ("audio_minutes_all_attempts", pilot["expected_audio_minutes"], round(audio / 60, 1)), ("audio_minutes_used", "", round(sum(float(r["audio_duration"]) for r in passed) / 60, 1)),
        ("peak_rss_mib", pilot["peak_rss_mib"], max(s["peak_rss_mib"] for s in sessions)), ("disk_mib", pilot["disk_mib_at_pilot_retry_rate"], round(size / 2 ** 20))]
    return [{"measure": a, "pilot_or_estimate": b, "production": c} for a, b, c in rows]


def measured(rows):
    """Measurements before and after preprocessing. The real and Alania values come from validate_preprocessing.py."""
    cache = MANIFESTS / f"processed_xtts_features_{load_preprocessing()['fingerprint']}.csv"
    if not cache.exists() or {r["sample_id"] for r in read_csv(cache)} != {r["sample_id"] for r in rows}:
        with ProcessPoolExecutor(6) as pool:
            write_csv(cache, list(pool.map(inspect, rows, chunksize=20)))
    own = {r["sample_id"]: r for r in read_csv(cache)}
    known = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / f"processed_full_features_{load_preprocessing()['fingerprint']}.csv")}
    return {"common_voice": [known["common_voice", r["paired_real_id"]] for r in rows], "alania": [known["alania", r["paired_alania_id"]] for r in rows], "xtts": [own[r["sample_id"]] for r in rows]}


def separability(found):
    """How well one technical measurement alone separates two sources: 0.5 not at all, 1 fully. No model."""
    table = []
    for stage in ("before", "after"):
        for metric in SHOWN:
            for left, right in (("xtts", "common_voice"), ("alania", "common_voice"), ("xtts", "alania")):
                a, b = (np.array([float(r[f"{stage}_{metric}"]) for r in found[s]]) for s in (left, right))
                area = mannwhitneyu(a, b).statistic / len(a) / len(b)
                table.append({"stage": stage, "metric": metric, "left": left, "right": right, "auc_either_direction": round(float(max(area, 1 - area)), 4), "ks": round(float(ks_2samp(a, b).statistic), 4)})
    return table


def draw(found):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharey=True)
    for line, stage, when in zip(axes, ("before", "after"), ("raw audio", "after preprocessing")):
        for axis, key, name in zip(line, ("leading_silence_s", "trailing_silence_s"), ("Leading", "Trailing")):
            limit = 1.5 if stage == "before" else 0.2
            for source, (color, label, style) in COLORS.items():
                values = np.sort([float(r[f"{stage}_{key}"]) for r in found[source]])
                axis.step(np.r_[0, values, max(limit, values[-1])], np.r_[0, np.arange(1, len(values) + 1) / len(values), 1] * 100, where="post", color=color, linestyle=style, linewidth=2, label=label)
            axis.set(title=f"{name} silence, {when}", xlabel="Seconds (40 dB below the loudest frame)", ylabel="Clips at or below (%)" if key.startswith("lead") else "", xlim=(-0.02 * limit, limit), ylim=(0, 102))
            axis.grid(color="#e3e3e3", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(REPORTS / "figures" / "xtts_edge_silence.png", dpi=160)


def main():
    made, tries, rows = read_csv(MANIFEST), read_csv(MANIFESTS / "xtts_attempts.csv"), [r for r in read_csv(MANIFESTS / "processed_xtts.csv") if r["quality_control_status"] == "pass"]
    table = cost(made, tries)
    write_csv(REPORTS / "xtts_production_summary.csv", table)
    write_csv(REPORTS / "xtts_failed_attempts.csv", [{k: t[k] for k in ("sample_id", "attempt", "generation_seed", "audio_duration", "silence_ratio", "chars_per_active_second", "peak_dbfs", "samples_at_full_scale", "leading_silence_s_40db", "trailing_silence_s_40db", "qc_reasons")} for t in tries if t["qc_status"] != "pass"] or [{"sample_id": "none"}])
    found, quality = measured(rows), []
    for stage in ("before", "after"):
        for metric in SHOWN:
            for source, some in found.items():
                values = [float(r[f"{stage}_{metric}"]) for r in some]
                quality.append({"stage": stage, "metric": metric, "source": source, "clips": len(values), **{f"p{q}": round(float(np.percentile(values, q)), 4) for q in QUANTILES}, "mean": round(float(np.mean(values)), 4)})
    write_csv(REPORTS / "xtts_technical_quality.csv", quality)
    write_csv(REPORTS / "xtts_source_separability.csv", separability(found))
    draw(found)
    for r in table:
        print(*r.values(), sep=" | ")
    for q in quality:
        print(*q.values(), sep=" | ")
    own = found["xtts"]
    print("cut risk start/end", sum(r["cut_risk_start"] == "True" for r in own), sum(r["cut_risk_end"] == "True" for r in own), "peak limited", sum(r["peak_limited"] == "True" for r in rows), "trimmed at start/end", sum(float(r["trimmed_start_s"]) > 0 for r in rows), sum(float(r["trimmed_end_s"]) > 0 for r in rows))


if __name__ == "__main__":
    main()
