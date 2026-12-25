"""Check processed audio and compare it with the raw audio.

    pilot    before/after table, codec delay, cut risk, example figures, listening list
    full     integrity checks, summary, balance (SMD and KS) and figures

Before and after use the same measurement code. Test clips are measured for quality
control only; no setting is chosen here.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy import signal
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_prep import load_config  # noqa: E402
from audio_prep.preprocess import frame_levels, resample  # noqa: E402
import analyze_datasets as base  # noqa: E402
from build_splits import views  # noqa: E402
from data_common import band_share_db, measure, read_csv, write_csv  # noqa: E402
from preprocess_dataset import MANIFESTS, codec_input, load_jobs, sample_hash  # noqa: E402

REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
WORKERS = 6
SOURCES = ("common_voice", "alania", "mms")
METRICS = ("duration", "trimmed_duration", "active_speech_s", "text_chars", "chars_per_active_s", "leading_silence_s",
           "trailing_silence_s", "edge_silence_s", "rms_dbfs", "active_rms_dbfs", "peak_dbfs", "bandwidth_hz",
           "band_6500_8000_db", "noise_floor_db")


def features(path):
    """The data-analysis measurements plus active RMS, the 6.5-8 kHz share and the noise floor."""
    m = measure(path)
    samples, rate = sf.read(str(path), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    levels, _ = frame_levels(mono, rate, 0.01)
    active = levels[levels >= levels.max() - 40]
    lead, trail = m["leading_silence_s_40db"], m["trailing_silence_s_40db"]
    return {
        "duration": m["measured_duration_s"], "active_speech_s": m["active_speech_s_40db"],
        "trimmed_duration": m["measured_duration_s"] - max(lead - base.EDGE, 0) - max(trail - base.EDGE, 0),
        "leading_silence_s": lead, "trailing_silence_s": trail, "edge_silence_s": lead + trail,
        "rms_dbfs": m["rms_dbfs"], "active_rms_dbfs": round(10 * math.log10(np.mean(10 ** (active / 10))), 3),
        "peak_dbfs": m["peak_dbfs"], "bandwidth_hz": m["bandwidth_hz"],
        "band_6500_8000_db": round(band_share_db(path), 3),
        # Tenth percentile of the frame levels relative to the loudest frame; floor at -100 dB.
        "noise_floor_db": round(max(float(np.percentile(levels, 10) - levels.max()), -100.0), 3),
        "samples_at_full_scale": int((np.abs(samples) >= 0.999).sum())}


def cut_risk(job, config):
    """Energy left outside the kept part that could be speech. Independent of the trim rule.

    Flag: at least 50 ms in a row above Lmax - 45 dB and above the noise floor + 6 dB.
    """
    samples, rate = sf.read(str(codec_input(job)), dtype="float64", always_2d=True)
    target = config["target_rate_hz"]
    levels, hop = frame_levels(resample(samples.mean(axis=1), rate, target), target, 0.01)
    limit = max(levels.max() - 45, np.percentile(levels, 10) + 6)
    first = math.ceil(float(job["trimmed_start_s"]) * target / hop)
    last = len(levels) - math.ceil(float(job["trimmed_end_s"]) * target / hop)
    longest = []
    for part in (levels[:first], levels[last:]):
        best = run = 0
        for loud in part > limit:
            run = run + 1 if loud else 0
            best = max(best, run)
        longest.append(best)
    return {"cut_risk_start": longest[0] >= 5, "cut_risk_end": longest[1] >= 5}


def codec_shift(job):
    """Delay and length change in ms caused by the added MP3 step."""
    if job["codec_origin"] == "original":
        return {}
    wave = [resample(x.mean(axis=1), r, 16000) for x, r in (
        sf.read(str(p), dtype="float64", always_2d=True) for p in (ROOT / job["file"], codec_input(job)))]
    lags = signal.correlation_lags(len(wave[1]), len(wave[0]))
    lag = lags[np.argmax(signal.correlate(wave[1], wave[0], method="fft"))]
    return {"codec_delay_ms": round(lag / 16, 2), "codec_length_change_ms": round((len(wave[1]) - len(wave[0])) / 16, 2)}


def inspect(job):
    config = load_config()
    result = {"source": job["source"], "sample_id": job["sample_id"]}
    for label, path in (("before", ROOT / job["file"]), ("after", ROOT / job["output_file"])):
        result.update({f"{label}_{k}": v for k, v in features(path).items()})
    result.update(cut_risk(job, config))
    result.update(codec_shift(job))
    samples, rate = sf.read(str(ROOT / job["output_file"]), dtype="float32")
    result["output_ok"] = bool(rate == 16000 and samples.ndim == 1 and np.isfinite(samples).all()
                               and sample_hash(samples, rate) == job["output_audio_hash"])
    return result


def load_inspected(name):
    """Processed manifest joined with measurements; cached per configuration."""
    rows = read_csv(MANIFESTS / f"processed_{name}.csv")
    cache = MANIFESTS / f"processed_{name}_features_{load_config()['fingerprint']}.csv"
    known = {(r["source"], r["sample_id"]): r for r in read_csv(cache)} if cache.exists() else {}
    good = [r for r in rows if r["quality_control_status"] == "pass"]
    if any((r["source"], r["sample_id"]) not in known for r in good):
        with ProcessPoolExecutor(WORKERS) as pool:
            found = list(pool.map(inspect, good, chunksize=20))
        write_csv(cache, found)
        known = {(r["source"], r["sample_id"]): r for r in read_csv(cache)}
    text = {(r["source"], r["sample_id"]): r["normalized_text"] for r in read_csv(MANIFESTS / "split_master.csv")}
    for r in good:
        r.update(known[r["source"], r["sample_id"]])
        chars = len(text[r["source"], r["sample_id"]])
        for label in ("before", "after"):
            r[f"{label}_text_chars"] = chars
            r[f"{label}_chars_per_active_s"] = chars / float(r[f"{label}_active_speech_s"])
        r.update({k: float(r[k]) for k in r if k.startswith(("before_", "after_"))})
        for k in ("applied_gain_db", "level_shortfall_db", "trimmed_start_s", "trimmed_end_s", "original_duration",
                  "processed_duration", "input_samples_at_full_scale", "activity_threshold_below_peak_db", "active_rms_out_dbfs"):
            r[k] = float(r[k])
        for k in ("peak_limited", "cut_risk_start", "cut_risk_end", "output_ok"):
            r[k] = r[k] == "True"
    return rows, good


def summary(rows, good):
    table = []
    for part in ("train", "validation", "test", "all"):
        for source in SOURCES:
            some = [r for r in good if r["source"] == source and part in ("all", r["split"])]
            if not some:
                continue
            limited = [r for r in some if r["peak_limited"]]
            total = sum(r["source"] == source and part in ("all", r["split"]) for r in rows)
            table.append({
                "split": part, "source": source, "clips": total, "failed": total - len(some),
                "hours_before": round(sum(r["original_duration"] for r in some) / 3600, 3),
                "hours_after": round(sum(r["processed_duration"] for r in some) / 3600, 3),
                "gain_db_median": round(float(np.median([r["applied_gain_db"] for r in some])), 2),
                "gain_db_max": round(max(r["applied_gain_db"] for r in some), 2),
                "level_target_missed": len(limited), "missed_share": round(len(limited) / len(some), 4),
                "missed_with_clipped_input": sum(r["input_samples_at_full_scale"] > 0 for r in limited),
                "shortfall_db_median": round(float(np.median([r["level_shortfall_db"] for r in limited])), 2) if limited else "",
                "shortfall_db_max": round(max(r["level_shortfall_db"] for r in limited), 2) if limited else "",
                "clips_with_input_samples_at_full_scale": sum(r["input_samples_at_full_scale"] > 0 for r in some),
                "clips_with_output_samples_at_full_scale": sum(r["after_samples_at_full_scale"] > 0 for r in some),
                "threshold_raised_by_noise": sum(r["activity_threshold_below_peak_db"] < 39.99 for r in some),
                "edge_silence_above_0.25_s_after": sum(r["after_edge_silence_s"] > 0.25 for r in some),
                "cut_risk_flag_start": sum(r["cut_risk_start"] for r in some),
                "cut_risk_flag_end": sum(r["cut_risk_end"] for r in some),
                "codec_32kHz_48kbps": sum(r["assigned_codec_profile"] == "32kHz_48kbps" for r in some),
                "codec_48kHz_64kbps": sum(r["assigned_codec_profile"] == "48kHz_64kbps" for r in some)})
    return table


def compare(left, right, scope):
    table = []
    for metric in METRICS:
        row = {**scope, "metric": metric, "n_left": len(left), "n_right": len(right)}
        for label in ("before", "after"):
            a, b = (np.array([r[f"{label}_{metric}"] for r in rows]) for rows in (left, right))
            ks, smd = base.distance(a, b)
            row.update({f"{label}_median_left": round(float(np.median(a)), 4),
                        f"{label}_median_right": round(float(np.median(b)), 4), f"{label}_smd": smd, f"{label}_ks": ks})
        table.append(row)
    return table


def balance(good):
    table = []
    for name, part, rows in views(good):
        by = {s: [r for r in rows if r["source"] == s] for s in SOURCES}
        real, fakes = by["common_voice"], by["alania"] + by["mms"]
        table += compare(real, fakes, {"dataset": name, "split": part, "comparison": "real vs all synthetic"})
        if name == "A":
            for source, role in (("alania", "real_core"), ("mms", "real_swap")):
                table += compare([r for r in real if r["role"] == role], by[source],
                                 {"dataset": name, "split": part, "comparison": f"matched real vs {source}"})
    return table


def integrity(rows, good):
    """Return a list of (check, violations)."""
    jobs = {(j["source"], j["sample_id"]): j for j in load_jobs()}
    config = load_config()
    real_profile = {j["pair_id"]: j["assigned_codec_profile"] for j in jobs.values() if j["source"] == "common_voice"}
    counts = Counter((r["split"], r["assigned_codec_profile"]) for r in rows if r["source"] == "common_voice")
    wanted = {("train", "32kHz_48kbps"): 2810, ("train", "48kHz_64kbps"): 1190, ("validation", "32kHz_48kbps"): 315,
              ("validation", "48kHz_64kbps"): 185, ("test", "32kHz_48kbps"): 316, ("test", "48kHz_64kbps"): 184}
    checks = [
        ("clips missing from the processed manifest", len(set(jobs) - {(r["source"], r["sample_id"]) for r in rows})),
        ("duplicate records", len(rows) - len({(r["source"], r["sample_id"]) for r in rows})),
        ("split differs from the sealed manifest", sum(r["split"] != jobs[r["source"], r["sample_id"]]["split"] for r in rows)),
        ("failed clips", len(rows) - len(good)),
        ("output is not 16 kHz mono finite audio with the recorded hash", sum(not r["output_ok"] for r in good)),
        ("clip and real partner have different codec profiles", sum(r["assigned_codec_profile"] != real_profile[r["pair_id"]] for r in rows)),
        ("codec profile counts differ from the split manifests", sum(abs(counts[k] - n) for k, n in wanted.items())),
        ("identical output audio for different clips", len(good) - len({r["output_audio_hash"] for r in good})),
        ("records from another configuration", sum(r["config_fingerprint"] != config["fingerprint"] for r in rows)),
        ("output peak above -1 dBFS", sum(r["after_peak_dbfs"] > -0.99 for r in good)),
        ("target level missed without peak limit", sum(not r["peak_limited"] and abs(r["active_rms_out_dbfs"] + 20) > 0.01 for r in good))]
    for name, column in (("A", "alania_replacement"), ("B", "mms")):
        for part in ("train", "validation", "test"):
            some = [r for r in rows if r["split"] == part and r["role"] != column]
            split = [Counter(r["assigned_codec_profile"] for r in some if (r["source"] == "common_voice") == real) for real in (True, False)]
            checks.append((f"codec profile counts differ between classes, {name} {part}", int(split[0] != split[1])))
    return checks


COLORS = {"common_voice": ("#257de0", "Common Voice (real)"), "alania": ("#f47230", "Alania (synthetic)"),
          "mms": ("#00b894", "MMS-TTS (synthetic)")}


def draw_distributions(good, name):
    """Training clips only, before and after, one row per measurement."""
    plt = base.setup_plots()
    train = [r for r in good if r["split"] == "train"]
    for file, items in (
            ("level_and_silence", (("edge_silence_s", np.arange(0, 2.55, 0.05), "Leading plus trailing silence (s)"),
                                   ("rms_dbfs", np.arange(-45, -9, 1), "Clip RMS level (dBFS)"),
                                   ("active_rms_dbfs", np.arange(-40, -9, 1), "Active speech RMS level (dBFS)"))),
            ("spectrum_and_noise", (("bandwidth_hz", np.arange(0, 24500, 500), "Estimated bandwidth (Hz)"),
                                    ("band_6500_8000_db", np.arange(-60, 1, 2), "Level of 6.5-8 kHz relative to 0-8 kHz (dB)"),
                                    ("noise_floor_db", np.arange(-100, 1, 4), "10th percentile frame level relative to the loudest frame (dB)")))):
        figure, axes = plt.subplots(3, 2, figsize=(11, 12), layout="constrained")
        for line, (metric, bins, label) in zip(axes, items):
            for axis, when, title in zip(line, ("before", "after"), ("Raw audio", "After preprocessing")):
                base.histogram(axis, [(np.array([r[f"{when}_{metric}"] for r in train if r["source"] == s]), *COLORS[s])
                                      for s in SOURCES], bins, label, title)
        figure.savefig(FIGURES / f"{name}_{file}.png")
        plt.close(figure)


def draw_balance(table, name):
    """Absolute SMD before and after, training parts of A and B."""
    plt = base.setup_plots()
    labels = {"duration": "Duration", "trimmed_duration": "Trimmed duration", "text_chars": "Text length",
              "chars_per_active_s": "Active speaking rate", "edge_silence_s": "Edge silence", "rms_dbfs": "RMS level",
              "active_rms_dbfs": "Active RMS level", "peak_dbfs": "Peak level", "bandwidth_hz": "Bandwidth",
              "band_6500_8000_db": "6.5-8 kHz level", "noise_floor_db": "Noise floor"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for axis, dataset in zip(axes, "AB"):
        found = {r["metric"]: r for r in table if (r["dataset"], r["split"], r["comparison"]) == (dataset, "train", "real vs all synthetic")}
        for y, metric in enumerate(reversed(labels)):
            before, after = abs(found[metric]["before_smd"]), abs(found[metric]["after_smd"])
            axis.plot([before, after], [y, y], color="#c4c4c4", linewidth=2, zorder=1)
            axis.scatter(before, y, s=60, color="#f47230", zorder=2, label="Raw audio" if not y else None)
            axis.scatter(after, y, s=60, color="#257de0", zorder=3, label="After preprocessing" if not y else None)
        axis.axvline(0.1, color="#191919", linewidth=0.8, linestyle="--")
        axis.annotate("0.1", (0.1, len(labels) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=8)
        axis.set(yticks=range(len(labels)), yticklabels=list(reversed(labels.values())), xlabel="Absolute standardised mean difference")
        axis.set_xlim(left=-0.04)
        axis.set_title(f"Dataset {dataset}, training part: real vs synthetic", loc="left")
        axis.legend(loc="lower right", fontsize=8)
    figure.savefig(FIGURES / f"{name}_smd.png")
    plt.close(figure)


def draw_examples(good):
    """Waveform and spectrogram of one pilot clip per source, raw and processed."""
    plt = base.setup_plots()
    figure, axes = plt.subplots(3, 4, figsize=(15, 9), layout="constrained")
    for line, source in zip(axes, SOURCES):
        some = sorted((r for r in good if r["source"] == source), key=lambda r: (r["before_duration"], r["sample_id"]))
        row = some[len(some) // 2]
        for column, (label, path) in enumerate((("raw", row["file"]), ("processed", row["output_file"]))):
            samples, rate = sf.read(str(ROOT / path), dtype="float64", always_2d=True)
            wave = samples.mean(axis=1)
            line[column].plot(np.arange(len(wave)) / rate, wave, color=COLORS[source][0], linewidth=0.5)
            line[column].set(ylim=(-1, 1), xlim=(0, row["before_duration"]), xlabel="Time (s)", ylabel="Amplitude")
            line[column].set_title(f"{COLORS[source][1]}, {label}", loc="left", fontsize=9)
            size = round(rate * 0.032)
            f, t, power = signal.spectrogram(wave, rate, "hann", size, size * 3 // 4)
            level = 10 * np.log10(power + 1e-14)
            axis = line[column + 2]
            axis.pcolormesh(t, f / 1000, level, cmap="Blues", vmin=level.max() - 80, vmax=level.max(), shading="nearest", rasterized=True)
            axis.set(ylim=(0, 16), xlim=(0, row["before_duration"]), xlabel="Time (s)", ylabel="Frequency (kHz)")
            axis.set_title(f"{label}, {rate / 1000:g} kHz sampling", loc="left", fontsize=9)
            axis.grid(False)
    figure.savefig(FIGURES / "preprocessing_pilot_examples.png")
    plt.close(figure)


def pilot():
    rows, good = load_inspected("pilot")
    table = []
    for source in SOURCES:
        some = [r for r in good if r["source"] == source]
        for metric in (*METRICS, "samples_at_full_scale"):
            a, b = (np.array([r.get(f"{w}_{metric}", 0) for r in some]) for w in ("before", "after"))
            table.append({"source": source, "metric": metric, "clips": len(some),
                          "before_median": round(float(np.median(a)), 3), "before_p5": round(float(np.percentile(a, 5)), 3),
                          "before_p95": round(float(np.percentile(a, 95)), 3), "after_median": round(float(np.median(b)), 3),
                          "after_p5": round(float(np.percentile(b, 5)), 3), "after_p95": round(float(np.percentile(b, 95)), 3)})
        for metric in ("codec_delay_ms", "codec_length_change_ms"):
            a = np.array([float(r[metric]) for r in some if r.get(metric)])
            if len(a):
                table.append({"source": source, "metric": metric, "clips": len(a), "after_median": round(float(np.median(a)), 2),
                              "after_p5": round(float(np.percentile(a, 5)), 2), "after_p95": round(float(np.percentile(a, 95)), 2)})
    write_csv(REPORTS / "preprocessing_pilot.csv", table)
    draw_examples(good)
    rng = random.Random(42)
    listening = []
    for source in SOURCES:
        some = [r for r in good if r["source"] == source]
        flagged = [r for r in some if r["cut_risk_start"] or r["cut_risk_end"]][:2]
        picked = flagged + rng.sample([r for r in some if r not in flagged], 4 - len(flagged))
        listening += [{"source": source, "why": "cut-risk flag" if r in flagged else "random", "raw_file": r["file"],
                       "processed_file": r["output_file"], "word_start_or_end_missing": "", "new_artifacts": "", "notes": ""}
                      for r in picked]
    if not (REPORTS / "listening_preprocessing.csv").exists():
        write_csv(REPORTS / "listening_preprocessing.csv", listening)
    for r in table:
        print(*r.values(), sep=" | ")
    for r in summary(rows, good):
        if r["split"] == "all":
            print(r)
    print("bad outputs", sum(not r["output_ok"] for r in good))


def full():
    rows, good = load_inspected("full")
    checks = integrity(rows, good)
    write_csv(REPORTS / "preprocessing_checks.csv", [{"check": n, "violations": v, "result": "fail" if v else "pass"} for n, v in checks])
    write_csv(REPORTS / "preprocessing_summary.csv", summary(rows, good))
    table = balance(good)
    write_csv(REPORTS / "preprocessing_balance.csv", table)
    draw_distributions(good, "preprocessing")
    draw_balance(table, "preprocessing")
    for name, violations in checks:
        print("PASS" if not violations else "FAIL", "|", name, "|", violations)
    for r in table:
        if r["comparison"] == "real vs all synthetic" and r["dataset"] in "AB":
            print(r["dataset"], r["split"], r["metric"], "|", r["before_smd"], r["before_ks"], "->", r["after_smd"], r["after_ks"])
    raise SystemExit(any(v for _, v in checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "full"))
    {"pilot": pilot, "full": full}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
