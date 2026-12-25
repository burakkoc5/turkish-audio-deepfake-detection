"""Check the feature code and the extracted features.

    pilot    compare with independent references on real training clips, check pilot output
    full     check training and validation features, write the summary tables

Ranges are read from training clips. Test features are not opened.
"""
import argparse
from collections import Counter
from pathlib import Path
import random
import sys

import numpy as np
from scipy import fft, linalg, signal
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import feature_names, load_config, select_columns  # noqa: E402
from features.filterbanks import triangular_filters  # noqa: E402
from features.lpc import autocorrelation  # noqa: E402
from features.pipeline import GROUPS, analyse  # noqa: E402
from features.stft import frame_signal, hann  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402
from extract_features import MANIFESTS, SOURCES, code_hash, feature_hash, load_jobs  # noqa: E402

REPORTS = ROOT / "reports"
DESCRIPTIONS = {"F1": "MFCC static", "F2": "MFCC static + delta + delta-delta", "F3": "LFCC static",
                "F4": "LFCC static + delta + delta-delta", "F5": "LPC coefficients a1-a16",
                "F6": "LPC residual and prediction statistics", "F7": "All classical features (F2 + F4 + F5 + F6)"}


def reference_errors(row, config):
    """Largest deviation from library results on one clip. Libraries are used only here and in tests."""
    from transformers.audio_utils import mel_filter_bank
    s, c, l = config["stft"], config["cepstrum"], config["lpc"]
    x, rate = sf.read(str(ROOT / row["audio_file"]), dtype="float64")
    ours = analyse(x, rate, config)
    window = signal.get_window("hann", s["frame_length"], fftbins=True)
    spectrum = signal.stft(x, rate, window, s["frame_length"], s["frame_length"] - s["frame_shift"], s["fft_size"],
                           boundary=None, padded=False, scaling="spectrum")[2].T * window.sum()
    power = np.abs(spectrum) ** 2 / (window ** 2).sum()
    bins = s["fft_size"] // 2 + 1
    edges = np.linspace(c["low_hz"], c["high_hz"], c["filters"] + 2)
    linear = np.array([np.interp(np.arange(bins) * rate / s["fft_size"], edges[i:i + 3], [0, 1, 0]) for i in range(c["filters"])]).T
    ceps = lambda bank: fft.dct(np.log(np.maximum(power @ bank, c["log_floor"])), type=2, norm="ortho")[:, :c["coefficients"]]
    mel = lambda n: mel_filter_bank(bins, n, c["low_hz"], c["high_hz"], rate)
    prediction, frames = ours["lpc"], frame_signal(x, s["frame_length"], s["frame_shift"]) * hann(s["frame_length"])
    r = autocorrelation(frames, l["order"])
    r[:, 0] *= 1 + l["regularization"]
    coefficient, error = 0.0, 0.0
    for i in np.flatnonzero(prediction.valid):
        solved = linalg.solve(linalg.toeplitz(r[i, :-1]), -r[i, 1:], assume_a="pos")
        coefficient = max(coefficient, np.abs(prediction.polynomial[i, 1:] - solved).max())
        error = max(error, abs(prediction.error[i] / (r[i, 0] + solved @ r[i, 1:]) - 1))
    return {"STFT vs scipy.signal.stft (relative to the largest magnitude)": np.abs(ours["stft"].spectrum - spectrum).max() / np.abs(spectrum).max(),
            "MFCC vs transformers filters + scipy DCT": np.abs(ours["mfcc"] - ceps(mel(c["filters"]))).max(),
            "LFCC vs numpy.interp filters + scipy DCT": np.abs(ours["lfcc"] - ceps(linear)).max(),
            "Log-Mel vs transformers filters": np.abs(ours["log_mel"] - np.log(np.maximum(power @ mel(config["log_mel"]["filters"]), config["log_mel"]["log_floor"]))).max(),
            "LPC coefficients vs direct Toeplitz solution": coefficient,
            "LPC prediction error vs direct Toeplitz solution (relative)": error,
            "Largest reflection coefficient magnitude in valid frames (must stay below 1)": np.abs(prediction.reflection[prediction.valid]).max()}


LIMITS = (1e-12, 1e-6, 1e-6, 1e-6, 1e-5, 1e-6, 1 - 1e-9)


def load_features(rows):
    vectors, frames, bad = [], [], Counter()
    for r in rows:
        with np.load(ROOT / r["feature_file"]) as data:
            vector, log_mel = data["vector"], data["log_mel"]
        bad["hash"] += feature_hash(vector, log_mel) != r["output_feature_hash"]
        bad["log_mel_shape"] += log_mel.shape != (int(r["frames"]), 80) or log_mel.dtype != np.float32
        bad["log_mel_finite"] += not np.isfinite(log_mel).all()
        vectors.append(vector)
        frames.append((log_mel.min(), log_mel.max()))
    return np.array(vectors), np.array(frames), bad


def data_checks(rows, vectors, bad, jobs, names):
    expected = lambda r: max(1, 1 + (round(float(r["audio_seconds"]) * 16000) - 400) // 160)
    train = vectors[[r["split"] == "train" for r in rows]]
    return [("Clips without a passed result", sum(r["status"] != "pass" for r in rows)),
            ("Clips missing from or added to the manifest", len({(j["source"], j["sample_id"]) for j in jobs} ^ {(r["source"], r["sample_id"]) for r in rows})),
            ("Clips listed twice", len(rows) - len({(r["source"], r["sample_id"]) for r in rows})),
            ("Test clips in the manifest", sum(r["split"] == "test" for r in rows)),
            ("Manifest keys that differ from the current audio, settings or code", sum(any(r[k] != j[k] for k in ("input_audio_hash", "config_hash", "code_hash")) for r, j in zip(rows, jobs))),
            ("Feature files that differ from their logged hash", bad["hash"]),
            ("Vectors with a wrong size", int(vectors.shape[1] != len(names))),
            ("Vectors with NaN or infinity", int((~np.isfinite(vectors)).any(axis=1).sum())),
            ("Log-Mel matrices with a wrong shape or type", bad["log_mel_shape"]),
            ("Log-Mel matrices with NaN or infinity", bad["log_mel_finite"]),
            ("Frame counts that differ from the clip length", sum(int(r["frames"]) != expected(r) for r in rows)),
            ("Constant features in the training part", int((np.ptp(train, axis=0) < 1e-9).sum())),
            ("Identical feature pairs in the training part", len(names) - len(np.unique(train, axis=1).T)),
            ("Identical vectors of different clips", len(vectors) - len(np.unique(vectors, axis=0)))]


def write_dimensions(names, vectors, rows):
    """One line per column: group membership, storage position and training range."""
    train = vectors[[r["split"] == "train" for r in rows]]
    member = {g: set(select_columns(names, g)) for g in GROUPS}
    keep = set(select_columns(names, "F7", exclude_energy=True))
    write_csv(REPORTS / "feature_dimensions.csv", [
        {"column": i, "feature": n, **{g: int(i in member[g]) for g in GROUPS}, "energy_related": int(i not in keep),
         **{k: f"{v:.6g}" for k, v in zip(("train_min", "train_median", "train_max", "train_std"),
                                          (train[:, i].min(), np.median(train[:, i]), train[:, i].max(), train[:, i].std()))}}
        for i, n in enumerate(names)])
    for g in GROUPS:
        print(g, DESCRIPTIONS[g], "|", len(member[g]), "| without energy:", len(member[g] & keep))


def summary(rows):
    table = []
    for split in ("train", "validation"):
        for source in SOURCES:
            some = [r for r in rows if (r["split"], r["source"]) == (split, source)]
            total = lambda key: sum(float(r[key]) for r in some if r.get(key))
            table.append({"split": split, "source": source, "clips": len(some), "failed": sum(r["status"] != "pass" for r in some),
                          "audio_hours": round(total("audio_seconds") / 3600, 3), "frames": int(total("frames")),
                          "lpc_silent_frames": int(total("lpc_silent_frames")),
                          "lpc_silent_share": round(total("lpc_silent_frames") / total("frames"), 5),
                          "clips_with_silent_frames": sum(int(r["lpc_silent_frames"]) > 0 for r in some),
                          "lpc_unstable_frames": int(total("lpc_unstable_frames")),
                          "extract_ms_median": round(float(np.median([float(r["extract_ms"]) for r in some])), 2),
                          "storage_mb": round(total("bytes") / 1e6, 1)})
    return table


def floor_use(rows, config):
    """Share of audible frames where a filter energy falls to the log floor. 200 training clips per source, seed 42."""
    rng, table = random.Random(42), []
    banks = (("Mel, 40 filters (MFCC)", "mel", 40), ("Linear, 40 filters (LFCC)", "linear", 40), ("Mel, 80 filters (log-Mel)", "mel", 80))
    for source in SOURCES:
        hits = {name: [] for name, _, _ in banks}
        for r in rng.sample([r for r in rows if (r["split"], r["source"]) == ("train", source)], 200):
            result = analyse(*sf.read(str(ROOT / r["audio_file"]), dtype="float64"), config)
            for name, scale, count in banks:
                weights = triangular_filters(result["stft"].frequencies, count, 0, 8000, scale)
                hits[name].append((result["stft"].power @ weights.T <= config["cepstrum"]["log_floor"])[~result["lpc"].silent])
        for name, parts in hits.items():
            hit = np.concatenate(parts)
            table.append({"source": source, "filter_bank": name, "clips": 200, "frames": len(hit),
                          "frames_with_a_floored_filter": round(float(hit.any(axis=1).mean()), 4),
                          "highest_filter_floored": round(float(hit[:, -1].mean()), 4), "lowest_filter_floored": round(float(hit[:, 0].mean()), 4)})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "full"))
    stage = parser.parse_args().stage
    config, names = load_config(), feature_names(load_config())
    rows = read_csv(MANIFESTS / f"features_{stage}.csv")
    pilot = read_csv(MANIFESTS / "features_pilot.csv")
    errors = [reference_errors(r, config) for r in pilot]
    table = []
    for name, limit in zip(errors[0], LIMITS):
        worst = max(e[name] for e in errors)
        table.append({"kind": "implementation", "check": name, "scope": f"{len(errors)} training clips", "value": f"{worst:.6g}",
                      "limit": f"{limit:.9g}", "result": "pass" if worst < limit else "fail"})
    jobs = load_jobs({"train", "validation"})
    if stage == "pilot":
        wanted = {(r["source"], r["sample_id"]): i for i, r in enumerate(rows)}
        jobs = sorted((j for j in jobs if (j["source"], j["sample_id"]) in wanted), key=lambda j: wanted[j["source"], j["sample_id"]])
    good = [r for r in rows if r["status"] == "pass"]
    vectors, ranges, bad = load_features(good)
    if len(good) == len(rows):
        table += [{"kind": "data", "check": n, "scope": f"{len(rows)} clips", "value": v, "limit": 0, "result": "fail" if v else "pass"}
                  for n, v in data_checks(rows, vectors, bad, jobs, names)]
    else:
        table.append({"kind": "data", "check": "Clips without a passed result", "scope": f"{len(rows)} clips",
                      "value": len(rows) - len(good), "limit": 0, "result": "fail"})
    for r in table:
        print(r["result"].upper(), "|", r["check"], "|", r["value"], "| limit", r["limit"])
    print("log-Mel range", ranges[:, 0].min(), ranges[:, 1].max(), "| frames per clip", min(int(r["frames"]) for r in good), max(int(r["frames"]) for r in good))
    print("largest absolute feature:", names[int(np.abs(vectors).max(axis=0).argmax())], np.abs(vectors).max())
    if stage == "full":
        write_csv(REPORTS / "feature_validation.csv", table)
        write_dimensions(names, vectors, good)
        write_csv(REPORTS / "feature_extraction_summary.csv", summary(rows))
        floors = floor_use(rows, config)
        write_csv(REPORTS / "feature_log_floor.csv", floors)
        for r in summary(rows) + floors:
            print(r)
    raise SystemExit(any(r["result"] == "fail" for r in table))


if __name__ == "__main__":
    main()
