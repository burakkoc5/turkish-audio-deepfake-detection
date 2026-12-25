"""One fixed high-pass filter on all simulated room responses.

    pilot    100 random reverberant pairs and every pair with a rumble clip; applies the acceptance rules
    build    material 1.2.0: only reverberant training and validation clips are made again

Material 1.1.0 and its manifest stay untouched. No detector is loaded.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy import signal
from scipy.stats import mannwhitneyu
import soundfile as sf
import yaml

from build_robustness import MANIFESTS, ROOT, generator, load_settings, process, read_mono
from audio_prep import distort
from data_common import read_csv, write_csv
from validate_robustness import inspect, rumble_share

CONFIG = yaml.safe_load((ROOT / "configs" / "phase6c.yaml").read_text(encoding="utf-8"))["room_filter"]
VERSION, REPORTS = CONFIG["material_version"], ROOT / "reports"
OLD, NEW = MANIFESTS / "robustness.csv", MANIFESTS / f"robustness_v{VERSION}.csv"
WORKERS = 12


def filtered(response):
    return distort.high_pass(response, CONFIG["order"], CONFIG["cutoff_hz"])


def band(samples, low=300, high=3000):
    return signal.sosfiltfilt(signal.butter(4, (low, high), "bandpass", fs=distort.RATE, output="sos"), samples)


def aligned(response):
    return response[int(np.argmax(np.abs(response))):]


def room_measures(direct):
    """Energy, early-to-late ratio and decay time (-5 to -25 dB, scaled to 60 dB) of the speech band.

    Zeros go in front: without them the band filter would mirror the direct sound at the edge.
    """
    rate, lead = distort.RATE, distort.RATE // 4
    energy = band(np.r_[np.zeros(lead), direct]) ** 2
    early, late = energy[:lead + rate // 20].sum(), energy[lead + rate // 20:].sum()
    curve = 10 * np.log10(np.cumsum(energy[::-1])[::-1] / energy.sum() + 1e-12)
    a, b = np.argmax(curve <= -5), np.argmax(curve <= -25)
    return {"speech_db": 10 * np.log10(energy.sum()), "c50": 10 * np.log10(early / (late + 1e-20)), "decay": 3 * (b - a) / rate}


def compare_room(name):
    old = aligned(read_mono(name))
    new = filtered(old)
    before, after = room_measures(old), room_measures(new)
    match = signal.correlate(band(new), band(old), method="fft")
    return {"room_file": name, "time_shift": int(np.argmax(match)) - (len(old) - 1), "strongest_peak_after": int(np.argmax(np.abs(new))), "speech_band_change_db": after["speech_db"] - before["speech_db"], "c50_before": before["c50"],
            "c50_change_db": after["c50"] - before["c50"], "decay_before": before["decay"], "decay_change": after["decay"] / before["decay"] - 1 if before["decay"] else 0.0}


def target_of(row, stage):
    folder = ROOT / "data" / ("pilot/room_filter" if stage == "pilot" else f"processed/robustness_v{VERSION}")
    return folder / row["split"] / "reverb" / row["source"] / f"{row['sample_id']}.wav"


def redo(job):
    row, stage = job
    plan = {k: v for k, v in row.items() if k in ("sample_id", "source", "split", "role", "pair_id", "clean_file", "clean_audio_hash", "condition", "room_file", "room")}
    return {**process(plan, filtered, target_of(row, stage)), "material_version": VERSION}


def shares(row):
    made, clean = (sf.read(str(ROOT / row[k]), dtype="float64")[0] for k in ("output_file", "clean_file"))
    speech = lambda x: 10 * np.log10(np.mean(band(x) ** 2) + 1e-20)  # noqa: E731
    return rumble_share(clean, distort.RATE), rumble_share(made, distort.RATE), speech(made)


def affected():
    return [r for r in read_csv(OLD) if r["condition"] == "reverb" and r["split"] != "test"]


def summary(rows, found, stage):
    """Before/after table per source; `found` maps a stage to the shares of the same rows."""
    table = []
    for source in ("common_voice", "alania", "mms"):
        mine = [i for i, r in enumerate(rows["before"]) if r["source"] == source]
        real = [i for i, r in enumerate(rows["before"]) if r["source"] == "common_voice"]
        for when in ("clean", "before", "after"):
            column = np.array([f[0 if when == "clean" else 1] for f in found["before" if when == "clean" else when]])
            line = {"stage": stage, "source": source, "when": when, "clips": len(mine), "share_below_60hz_median": float(np.median(column[mine])), "share_below_60hz_p95": float(np.percentile(column[mine], 95)),
                    "rumble_clips": int((column[mine] > 0.3).sum()), "rumble_rate": float((column[mine] > 0.3).mean()),
                    "auc_against_real": float(mannwhitneyu(column[mine], column[real]).statistic / len(mine) / len(real))}
            if when != "clean":
                get = lambda k: np.array([float(rows[when][i][k]) for i in mine])  # noqa: E731, B023
                line.update({"envelope_correlation_median": float(np.median(get("envelope_correlation"))), "level_change_db_median": float(np.median(get("level_change_db"))),
                             "speech_band_db_median": float(np.median([found[when][i][2] for i in mine])), "peak_limited": sum(rows[when][i]["peak_limited"] in (True, "True") for i in mine),
                             "samples_over_full_scale_clips": int((get("samples_over_full_scale") > 0).sum()), "lowest_active_dbfs": float(get("active_rms_out_dbfs").min())})
            table.append({k: round(v, 5) if isinstance(v, float) else v for k, v in line.items()})
    return table


def run(rows, stage):
    with ProcessPoolExecutor(WORKERS) as pool:
        made = list(pool.map(redo, [(r, stage) for r in rows], chunksize=16))
        if any(r["status"] != "pass" for r in made):
            raise SystemExit([(r["sample_id"], r["failure_reason"]) for r in made if r["status"] != "pass"][:5])
        found = {"before": list(pool.map(shares, rows, chunksize=16)), "after": list(pool.map(shares, made, chunksize=16))}
        rooms = list(pool.map(compare_room, sorted({r["room_file"] for r in rows}), chunksize=16))
        checked = list(pool.map(inspect, made, chunksize=16))
    bad = sum(not (c["hash_ok"] and c["clean_ok"] and c["format_ok"] and c["length_ok"]) for c in checked)
    table = summary({"before": rows, "after": made}, found, stage)
    p95 = lambda k: float(np.percentile([abs(r[k]) for r in rooms], 95))  # noqa: E731
    at = {(r["source"], r["when"]): r for r in table}
    gap = lambda w: at["alania", w]["rumble_rate"] - at["common_voice", w]["rumble_rate"]  # noqa: E731
    a = CONFIG["accept"]
    middle = lambda some: float(np.median([float(r["envelope_correlation"]) for r in some]))  # noqa: E731
    rules = [("speech band change, dB", p95("speech_band_change_db"), a["max_speech_band_change_db"]), ("C50 change, dB", p95("c50_change_db"), a["max_c50_change_db"]),
             ("decay time change, relative", p95("decay_change"), a["max_decay_time_change"]), ("largest time shift in the speech band, samples", max(abs(r["time_shift"]) for r in rooms), a["max_time_shift_samples"]),
             ("rumble gap Alania - real after (limit: before)", gap("after"), gap("before") - 1e-9), ("median envelope correlation loss", middle(rows) - middle(made), 0.01), ("damaged outputs", bad, 0)]
    write_csv(REPORTS / f"room_filter_{stage}.csv", table)
    write_csv(REPORTS / f"room_filter_{stage}_rules.csv", [{"rule": n, "value": round(float(v), 5), "limit": round(float(m), 5), "result": "pass" if v <= m else "fail"} for n, v, m in rules])
    write_csv(MANIFESTS / f"room_filter_{stage}_rooms.csv", rooms)
    for line in table:
        print(*line.values(), sep=" | ")
    for n, v, m in rules:
        print("PASS" if v <= m else "FAIL", "|", n, "|", round(float(v), 5), "| limit", round(float(m), 5))
    return made, all(v <= m for _, v, m in rules)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "build"))
    stage, rows, gate = parser.parse_args().stage, affected(), REPORTS / "room_filter_decision.json"
    if stage == "pilot":
        pairs = sorted({r["pair_id"] for r in rows})
        chosen = set(generator(load_settings(), "room_filter", "pilot", 0).permutation(pairs)[:CONFIG["pilot_pairs"]])
        with ProcessPoolExecutor(WORKERS) as pool:
            loud = [s[1] > 0.3 for s in pool.map(shares, rows, chunksize=16)]
        flagged = {r["pair_id"] for r, bad in zip(rows, loud) if bad}
        print(f"pilot: {len(chosen)} random pairs and {len(flagged - chosen)} more pairs with rumble")
        _, good = run([r for r in rows if r["pair_id"] in chosen | flagged], stage)
        gate.write_text(json.dumps({"accepted": good, "filter": CONFIG}, indent=1) + "\n", encoding="utf-8")
        return
    if not gate.exists() or json.loads(gate.read_text(encoding="utf-8")) != {"accepted": True, "filter": CONFIG}:
        raise SystemExit("the pilot did not accept this filter")
    made, good = run(rows, stage)
    if not good:
        raise SystemExit("the full material breaks an acceptance rule; no manifest was written")
    new = {(r["split"], r["source"], r["sample_id"]): r for r in made}
    write_csv(NEW, [new.get((r["split"], r["source"], r["sample_id"]), {**r, "material_version": "1.1.0"}) for r in read_csv(OLD) if r["split"] != "test"])
    print("manifest", NEW.name)


if __name__ == "__main__":
    main()
