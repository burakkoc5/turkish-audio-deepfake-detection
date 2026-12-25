"""Checks around the XTTS-v2 test material. Run in the main environment.

    plan      the sealed 400-clip plan and its reference recordings
    pilot     the pilot plan and, if present, the pilot clips
    output    the finished production manifest
    processed the preprocessed production clips, their pairs and separation

No detector is loaded and no test clip is scored.
"""
import argparse
import subprocess
import sys

import pyarrow.parquet as pq
import soundfile as sf

from preprocess_dataset import load_config as load_preprocessing, sample_hash
from data_common import measure, normalize_text, read_csv
from validate_svm import report
from xtts_common import ALANIA, MANIFEST, MANIFESTS, PILOT, PLAN, ROOT, file_hash, load_config, quality, samples_hash, seed_of


def grams(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def context():
    columns = ["id", "voice_id", "voice_type", "generator", "text_spoken"]
    return {r["id"]: r for r in pq.read_table(MANIFESTS / "alania_context.parquet", columns=columns).to_pylist()}


def reference_problems(files):
    """Readable, 7-30 s, not clipped and mostly speech. The level is measured, not judged."""
    bad, found = 0, []
    for name in sorted(files):
        path = ALANIA / name
        try:
            m = measure(path)
        except Exception:
            bad += 1
            continue
        samples = sf.read(str(path), dtype="float32")[0]
        ratio = 1 - m["active_speech_s_40db"] / m["measured_duration_s"]
        found.append((m["measured_duration_s"], m["rms_dbfs"], ratio))
        bad += not 7 <= m["measured_duration_s"] <= 30 or int((abs(samples) >= 0.999).sum()) > 0 or ratio > 0.5 or m["rms_dbfs"] < -50
    for label, values in zip(("seconds", "RMS dBFS", "silence ratio"), zip(*found)):
        print(f"references, {label}: {min(values):.2f} to {max(values):.2f}")
    return bad


def plan():
    rows, master, about = read_csv(PLAN), read_csv(MANIFESTS / "split_master.csv"), context()
    seen = [r for r in master if r["split"] != "test"]
    test = {(r["source"], r["pair_id"]): r for r in master if r["split"] == "test"}
    links = [(about[r["paired_alania_id"]], about[r["reference_id"]], r) for r in rows]
    per_voice = {}
    for r in rows:
        per_voice.setdefault(r["voice_id"], set()).add(r["reference_id"])
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True)
    real = [test.get(("common_voice", r["pair_id"])) for r in rows]
    known = [test.get(("alania", r["pair_id"])) for r in rows]
    report([
        ("Split and plan seal broken", int(seal.returncode != 0)),
        ("Planned clips other than 400, or listed twice", abs(len(rows) - 400) + len(rows) - len({r["planned_sample_id"] for r in rows})),
        ("Voices other than 229", abs(len(per_voice) - 229)), ("Voices with more than one reference recording", sum(len(v) != 1 for v in per_voice.values())),
        ("Reference recordings missing on disk", sum(not (ALANIA / r["reference_file"]).exists() for r in rows)),
        ("Reference recordings that are unreadable, clipped, mostly silent or not 7-30 s long", reference_problems({r["reference_file"] for r in rows})),
        ("References that are not designed synthetic voices of VoxCPM2", sum(b["voice_type"] != "designed-identity" or "VoxCPM2" not in b["generator"] for _, b, _ in links)),
        ("Reference voice differs from the voice in the original metadata", sum(len({a["voice_id"], b["voice_id"], r["voice_id"]}) != 1 for a, b, r in links)),
        ("Reference is the target clip", sum(a["id"] == b["id"] for a, b, _ in links)), ("Reference has the target text", sum(normalize_text(a["text_spoken"]) == normalize_text(b["text_spoken"]) for a, b, _ in links)),
        ("Target text differs from the paired Alania clip", sum(a["text_spoken"] != r["test_text"] for a, _, r in links)),
        ("Reference voices in training or validation", len(set(per_voice) & {r["speaker"].split(":")[-1] for r in seen})),
        ("Target or reference text groups in training or validation", len({r[k] for r in rows for k in ("text_group", "reference_text_group")} & {r["text_group"] for r in seen})),
        ("References used as clips of any split", len({r["reference_id"] for r in rows} & {r["sample_id"] for r in master})),
        ("Planned clips without a real test partner and its MP3 profile", sum(p is None or not p["codec_profile"] for p in real)),
        ("Planned clips not linked to the Alania test clip of the same pair", sum(k is None or k["sample_id"] != r["paired_alania_id"] for k, r in zip(known, rows))),
        ("Target texts longer than the Turkish limit of 226 characters, or with digits", sum(len(r["test_text"]) > 226 or any(c.isdigit() for c in r["test_text"]) for r in rows))], "xtts_checks_plan")


def pilot():
    rows, sealed, about, config = read_csv(PILOT / "pilot_plan.csv"), read_csv(PLAN), context(), load_config()
    pool = {r["sample_id"]: r for r in read_csv(MANIFESTS / "candidate_pool.csv") if r["source"] == "alania"}
    every = {r["normalized_text"] for r in read_csv(MANIFESTS / "text_groups.csv")}
    target = [grams(normalize_text(r["test_text"])) for r in sealed]
    texts = [normalize_text(r["text"]) for r in rows]
    close = sum(any(len(grams(t) & g) / len(grams(t) | g) >= 0.5 for g in target) for t in texts)
    checks = [
        ("Pilot clips other than 20, or repeated texts", abs(len(rows) - 20) + len(texts) - len(set(texts))),
        ("Pilot voices in the sealed plan", len({r["reference_voice_id"] for r in rows} & {r["voice_id"] for r in sealed})),
        ("Pilot references outside the training side", sum(pool[r["reference_id"]]["speaker_zone"] != "train" or pool[r["reference_id"]]["text_zone"] != "train" for r in rows)),
        ("Pilot references that are not designed synthetic voices", sum(about[r["reference_id"]]["voice_type"] != "designed-identity" for r in rows)),
        ("Pilot texts that occur in any dataset", len(set(texts) & every)), ("Pilot texts close to a planned text", close),
        ("Pilot references that are unreadable, clipped, mostly silent or not 7-30 s long", reference_problems({r["reference_file"] for r in rows}))]
    made = PILOT / "pilot_manifest.csv"
    if made.exists():
        checks += output_checks(read_csv(made), [r["sample_id"] for r in rows], {r["sample_id"]: r["text"] for r in rows}, config, "reference_file")
    report(checks, "xtts_checks_pilot")


def output_checks(rows, planned, texts, config, reference_key):
    def differs(r):
        path = ROOT / r["output_file"]
        return not path.exists() or samples_hash(sf.read(str(path), dtype="float32")[0]) != r["output_audio_hash"]
    kept = [r for r in rows if r["output_file"]]
    info = [sf.info(str(ROOT / r["output_file"])) for r in kept if (ROOT / r["output_file"]).exists()]
    return [
        ("Planned clips missing from the manifest, or extra clips", len(set(planned) ^ {r["sample_id"] for r in rows}) + len(rows) - len(set(planned))),
        ("Clips without audio", len(rows) - len(kept)), ("Audio that is missing or differs from its hash", sum(map(differs, kept))),
        ("Audio that is not 24 kHz mono float", sum((i.samplerate, i.channels, i.subtype) != (24000, 1, "FLOAT") for i in info)),
        ("Seeds that do not follow the rule", sum(int(r["generation_seed"]) != seed_of(config, r["sample_id"], int(r["retry_count"])) for r in rows)),
        ("Clips made with other settings", sum(r["generation_config_hash"] != config["generation_config_hash"] for r in rows)),
        ("Quality status that cannot be reproduced", sum((quality(ROOT / r["output_file"], texts[r["sample_id"]], config["quality"])[1] or "") != r["qc_reasons"].replace("token_limit_truncation", "").strip(";") for r in kept)),
        ("Reference recordings that changed", sum(file_hash(ALANIA / r[reference_key]) != r["reference_audio_hash"] for r in rows))]


def output():
    rows, sealed = read_csv(MANIFEST), read_csv(PLAN)
    references = {r["planned_sample_id"]: r["reference_file"] for r in sealed}
    rows = [{**r, "reference_file": references.get(r["sample_id"], "")} for r in rows]
    passed = sum(r["qc_status"] == "pass" for r in rows)
    print(f"passed the technical checks: {passed} of {len(sealed)} planned clips")
    report(output_checks(rows, list(references), {r["planned_sample_id"]: r["test_text"] for r in sealed}, load_config(), "reference_file"), "xtts_checks_output")


def processed():
    rows, made, sealed, master = read_csv(MANIFESTS / "processed_xtts.csv"), read_csv(MANIFEST), {r["planned_sample_id"]: r for r in read_csv(PLAN)}, read_csv(MANIFESTS / "split_master.csv")
    settings, seen = load_preprocessing(), [r for r in master if r["split"] != "test"]
    test = {(r["source"], r["pair_id"]): r for r in master if r["split"] == "test"}
    shared = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv")}
    passed, by_id = {r["sample_id"] for r in made if r["qc_status"] == "pass"}, {r["sample_id"]: r for r in made}
    good = [r for r in rows if r["quality_control_status"] == "pass"]

    def audio(r):
        samples, rate = sf.read(str(ROOT / r["output_file"]), dtype="float32")
        return rate != 16000 or samples.ndim != 1 or sample_hash(samples, rate) != r["output_audio_hash"] or abs(samples).max() > 10 ** (settings["level"]["peak_limit_dbfs"] / 20) + 1e-4
    partners = [(shared.get(("common_voice", r["paired_real_id"])), shared.get(("alania", r["paired_alania_id"])), r) for r in rows]
    report([
        ("Passing clips missing from the processed manifest, or extra or repeated clips", len(passed ^ {r["sample_id"] for r in rows}) + len(rows) - len({r["sample_id"] for r in rows})),
        ("Clips that failed preprocessing", len(rows) - len(good)), ("Output that is not 16 kHz mono with the recorded hash and peak limit", sum(map(audio, good))),
        ("Another preprocessing version or configuration", sum((r["preprocessing_version"], r["config_fingerprint"]) != ("1.0.0", settings["fingerprint"]) for r in rows)),
        ("Configuration differs from the other sources", len({r["config_fingerprint"] for r in shared.values()} ^ {settings["fingerprint"]})),
        ("MP3 profile differs from the real partner", sum(r["assigned_codec_profile"] != test["common_voice", r["pair_id"]]["codec_profile"] for r in rows)),
        ("Real or Alania partner missing, failed or not a test clip of the pair", sum(a is None or b is None or any(x["quality_control_status"] != "pass" or x["split"] != "test" or x["pair_id"] != r["pair_id"] for x in (a, b)) for a, b, r in partners)),
        ("Input file differs from the generated file", sum(file_hash(ROOT / by_id[r["sample_id"]]["output_file"]) != r["input_audio_hash"] for r in rows)),
        ("Identical audio for different clips", len(made) - len({r["output_audio_hash"] for r in made}) + len(good) - len({r["output_audio_hash"] for r in good})),
        ("Text, reference, voice or target differs from the sealed plan", sum((r["target_text"], r["synthetic_reference_id"], r["synthetic_reference_voice_id"], r["target_text_id"], r["text_group"]) != tuple(sealed[r["sample_id"]][k] for k in ("test_text", "reference_id", "voice_id", "paired_alania_id", "text_group")) for r in made)),
        ("Voices also in training or validation", len({r["synthetic_reference_voice_id"] for r in made} & {r["speaker"] for r in seen})),
        ("Text groups also in training or validation", len({r["text_group"] for r in made} & {r["text_group"] for r in seen})),
        ("References used as clips of any split", len({r["synthetic_reference_id"] for r in made} & {r["sample_id"] for r in master})),
        ("Pilot clips or pilot voices in the production", sum(r["sample_id"].startswith("xtts_pilot") for r in made) + len({r["synthetic_reference_voice_id"] for r in made} & {r["reference_voice_id"] for r in read_csv(PILOT / "pilot_plan.csv")})),
        ("Attempts whose seed or stopping point breaks the retry rule", retry_problems(made))], "xtts_checks_processed")


def retry_problems(made):
    config, tries = load_config(), {}
    for t in read_csv(MANIFESTS / "xtts_attempts.csv"):
        tries.setdefault(t["sample_id"], []).append(t)
    bad = len(set(tries) ^ {r["sample_id"] for r in made})
    for r in made:
        some = tries.get(r["sample_id"], [])
        status = [t["qc_status"] for t in some]
        bad += [int(t["generation_seed"]) for t in some] != [seed_of(config, r["sample_id"], a) for a in range(len(some))] or "pass" in status[:-1] or (status[-1:] != ["pass"] and len(some) != config["retry"]["max_attempts"]) or len(some) - 1 != int(r["retry_count"])
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("plan", "pilot", "output", "processed"))
    {"plan": plan, "pilot": pilot, "output": output, "processed": processed}[parser.parse_args().stage]()
