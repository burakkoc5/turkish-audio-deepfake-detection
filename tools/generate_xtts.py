"""Turkish XTTS-v2 speech on CPU. Run in the separate XTTS environment.

    pilot-plan   20 pilot texts and training-side Alania references (needs no model)
    download     needs --licence-accepted-by-user, after the user accepted the model licence
    bench        thread counts on three pilot texts
    concurrency  one against two processes, with few threads
    pilot        20 pilot clips, timing, conditioning cache and repeatability
    estimate     production time from the pilot measurements
    repeat       five pilot clips again in a new process
    generate     the sealed plan of 400 clips; refuses until production_approved is true

Clips are saved as 32-bit float WAV at 24 kHz, exactly as the model returns them. No clip
is ever scored with a detector here, and quality rules never look at detector output.
Model: coqui/XTTS-v2, Coqui Public Model License 1.0.0 (non-commercial, outputs included).
"""
import argparse
from collections import Counter
import datetime
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from data_common import read_csv, write_csv
from xtts_common import (ALANIA, MANIFEST, MANIFESTS, MODEL_DIR, PILOT, PLAN, RAW, REPORTS, ROOT, file_hash, load_config,
                         quality, samples_hash, seed_of, with_retries)

CONVERTED = MODEL_DIR / "converted" / "model.pth"
ACCEPTANCE = MODEL_DIR / "licence_acceptance.json"
FFMPEG = ROOT / ".venv-xtts" / "ffmpeg-shared" / "bin"
PILOT_PLAN = PILOT / "pilot_plan.csv"
LISTENING = REPORTS / "xtts_listening_qc.csv"
HUMAN = ("pronunciation_notes", "missing_words", "repeated_words", "truncation", "naturalness_1_to_5", "artifacts", "notes")
THREADS = (4, 6, 8, 12)
PILOT_TEXTS = [
    "Kapıyı kim çaldı acaba?",
    "Bu sabah çayı fazla demlemişim.",
    "Irmağın öbür kıyısında ışık yanıyordu.",
    "Gözlüğümü yine arabada unutmuşum!",
    "Üst kattaki komşumuz yeni taşındı.",
    "Pazardan iki kilo üzüm, biraz da ceviz aldık.",
    "Sence bu renk salona yakışır mı, yoksa koyu mu kalır?",
    "Kardeşim ilk maaşıyla anneme şal almış.",
    "Otobüs durağında beklerken sırılsıklam oldum.",
    "Çiçekleri haftada bir sulamak yeterli olur.",
    "Ağabeyim İzmir'deki işinden ayrılıp köye döndü.",
    "Lütfen telefonlarınızı sessize alın, film birazdan başlıyor.",
    "Bahçedeki erik ağacı bu yıl hiç meyve vermedi.",
    "Hava kararmadan kampa ulaşmak için hızlı yürümemiz gerekiyor.",
    "Marangoz, eski dolabın kapağını ölçüp yenisini bir günde yaptı.",
    "Bugün kütüphane kapalı; ödünç aldığın romanları yarın götürürsün.",
    "Jeologlar, vadideki kaya katmanlarını inceleyerek bölgenin geçmişini anlamaya çalışıyor.",
    "Balıkçılar fırtına uyarısını duyunca ağlarını toplayıp limana dönmeye karar verdiler.",
    "Yüzme kursuna yazılan çocuklar, önce nefes almayı, sonra suyun üzerinde durmayı öğreniyor.",
    "Ninemin anlattığı masallarda hep uzak bir dağın ardında yaşayan, gülmeyi unutmuş bir padişah vardı.",
]


def pilot_plan():
    """Same reference rule as the sealed plan (shortest clip of 7-30 s), on training voices and texts only."""
    p = load_config()["pilot"]
    low, high = p["reference_seconds"]
    best = {}
    for r in read_csv(MANIFESTS / "candidate_pool.csv"):
        if (r["source"] == "alania" and r["speaker_zone"] == r["text_zone"] == "train" and not r["exclusion_reason"]
                and float(r["trimmed_duration"]) >= low and float(r["duration"]) <= high):
            key = (float(r["duration"]), r["sample_id"])
            if r["speaker"] not in best or key < best[r["speaker"]][0]:
                best[r["speaker"]] = (key, r)
    rng = random.Random(p["seed"])
    voices = rng.sample(sorted(best), p["reference_voices"])
    order = voices + voices[:p["clips"] - len(voices)]
    rng.shuffle(order)
    rows = [{"sample_id": f"xtts_pilot_{i:02d}", "text": text, "reference_id": best[v][1]["sample_id"], "reference_voice_id": v,
             "reference_file": f"clips/{best[v][1]['sample_id']}.flac", "reference_duration": best[v][1]["duration"]}
            for i, (text, v) in enumerate(zip(PILOT_TEXTS, order, strict=True))]
    if PILOT_PLAN.exists() and [{k: str(v) for k, v in r.items()} for r in rows] != read_csv(PILOT_PLAN):
        raise SystemExit("a different pilot plan exists; refusing to replace it")
    write_csv(PILOT_PLAN, rows)
    print(len(rows), "texts,", len(voices), "voices,", "reference seconds", sorted(float(r["reference_duration"]) for r in rows))


def download(accepted):
    if not accepted and not ACCEPTANCE.exists():
        raise SystemExit("the user must read and accept the Coqui Public Model License first; nothing was downloaded")
    from huggingface_hub import hf_hub_download
    model, hashes = load_config()["model"], {}
    for name, expected in model["files"].items():
        path = hf_hub_download(model["repository"], name, revision=model["revision"], local_dir=MODEL_DIR)
        hashes[name] = file_hash(path)
        if expected and hashes[name] != expected:
            raise SystemExit(f"{name}: unexpected hash")
    if not ACCEPTANCE.exists():
        ACCEPTANCE.write_text(json.dumps({"licence": model["licence"], "licence_sha256": hashes["LICENSE.txt"], "accepted_by": "user, with --licence-accepted-by-user",
                                          "recorded_on": datetime.date.today().isoformat()}, indent=1) + "\n", encoding="utf-8")
    (REPORTS / "xtts_model.json").write_text(json.dumps({**{k: model[k] for k in ("repository", "revision", "licence", "output_rate_hz")}, "sha256": {**hashes, "converted/model.pth": convert(MODEL_DIR / "model.pth")}}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(hashes, indent=1))


def convert(original):
    """The library rewrites a checkpoint in place at the first load (its config object becomes a dict).

    It gets a copy, so that the published file keeps its hash. All tensors must stay equal.
    """
    prepare_libraries()
    import torch
    from TTS.tts.models.xtts import Xtts, _legacy_safe_globals
    if not CONVERTED.exists():
        CONVERTED.parent.mkdir(exist_ok=True)
        temporary = CONVERTED.with_suffix(".part")
        shutil.copyfile(original, temporary)
        Xtts._load_checkpoint(None, temporary)
        temporary.replace(CONVERTED)
    with _legacy_safe_globals():
        first = torch.load(original, map_location="cpu", weights_only=True, mmap=True)["model"]
    second = torch.load(CONVERTED, map_location="cpu", weights_only=True, mmap=True)["model"]
    if list(first) != list(second) or not all(first[k].dtype == second[k].dtype and torch.equal(first[k], second[k]) for k in first):
        raise SystemExit("the converted checkpoint has other weights than the original")
    print(len(first), "tensors are equal in the original and the converted checkpoint")
    return file_hash(CONVERTED)


def prepare_libraries():
    os.add_dll_directory(str(FFMPEG))  # TorchCodec needs shared FFmpeg libraries.
    os.environ["PATH"] = str(FFMPEG) + os.pathsep + os.environ["PATH"]


class Synthesizer:
    """The official Xtts class with local files. Conditioning latents are kept per reference."""

    def __init__(self, threads):
        if not ACCEPTANCE.exists():
            raise SystemExit("no licence acceptance is recorded; run download first")
        prepare_libraries()
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        self.torch, self.config, self.cache = torch, load_config(), {}
        torch.set_num_threads(threads)
        for name, expected in json.loads((REPORTS / "xtts_model.json").read_text(encoding="utf-8"))["sha256"].items():
            if file_hash(MODEL_DIR / name) != expected:
                raise SystemExit(f"{name} differs from the recorded hash")
        settings = XttsConfig()
        settings.load_json(str(MODEL_DIR / "config.json"))
        self.model = Xtts.init_from_config(settings)
        self.model.load_checkpoint(settings, checkpoint_path=str(CONVERTED), vocab_path=str(MODEL_DIR / "vocab.json"), eval=True)
        self.model.eval()
        self.code_limit = self.model.gpt.max_gen_mel_tokens - 1  # The start token counts towards the limit.
        self.rate = settings.audio.output_sample_rate

    def condition(self, reference):
        """Return (latents, seconds spent now); zero seconds if the reference is cached."""
        start, seconds = time.perf_counter(), 0.0
        if reference not in self.cache:
            self.cache[reference] = self.model.get_conditioning_latents(audio_path=str(ALANIA / reference), **self.config["generation"]["conditioning"])
            seconds = time.perf_counter() - start
        return self.cache[reference], seconds

    def __call__(self, text, reference, seed):
        latents, conditioning = self.condition(reference)
        self.torch.manual_seed(seed)
        start = time.perf_counter()
        out = self.model.inference(text, self.config["generation"]["language"], *latents, **self.config["generation"]["inference"])
        return np.asarray(out["wav"], dtype=np.float32), int(out["gpt_latents"].shape[1]), time.perf_counter() - start, conditioning


def save_wave(path, wave, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    sf.write(str(temporary), wave, rate, format="WAV", subtype="FLOAT")
    temporary.replace(path)


def attempts(speak, sample_id, text, reference, folder):
    """All attempts of one clip. Every attempt is kept on disk, also a failed one."""
    config = speak.config

    def once(attempt, seed):
        path = folder / f"{sample_id}_a{attempt}.wav"
        record = {"sample_id": sample_id, "attempt": attempt, "generation_seed": seed, "generation_config_hash": config["generation_config_hash"]}
        try:
            wave, codes, seconds, conditioning = speak(text, reference, seed)
            if not len(wave) or not np.isfinite(wave).all():
                return {**record, "qc_status": "fail", "qc_reasons": "empty_or_non_finite"}
            save_wave(path, wave, speak.rate)
        except Exception as error:
            return {**record, "qc_status": "fail", "qc_reasons": f"generation_error:{type(error).__name__}"}
        m, reasons = quality(path, text, config["quality"], codes, speak.code_limit)
        return {**record, "output_file": path.relative_to(ROOT).as_posix(), "output_audio_hash": samples_hash(wave), "sample_rate": speak.rate,
                "audio_duration": round(len(wave) / speak.rate, 4), "audio_codes": codes, "generation_time": round(seconds, 3), "conditioning_time": round(conditioning, 3),
                **{k: m.get(k) for k in ("rms_dbfs", "peak_dbfs", "silence_ratio", "chars_per_active_second", "leading_silence_s_40db", "trailing_silence_s_40db", "samples_at_full_scale", "bandwidth_hz")},
                "qc_status": "fail" if reasons else "pass", "qc_reasons": reasons}
    return with_retries(config, sample_id, once)


def memory():
    import psutil
    info = psutil.Process().memory_info()
    return {"rss_mib": info.rss >> 20, "peak_rss_mib": getattr(info, "peak_wset", info.rss) >> 20}


def bench():
    plan = read_csv(PILOT_PLAN)
    speak, table = Synthesizer(THREADS[0]), []
    some = [plan[0], plan[9], plan[18]]
    speak(some[0]["text"], some[0]["reference_file"], 0)  # Warm-up; also fills the cache for one voice.
    for r in some:
        speak.condition(r["reference_file"])
    for round_number in range(2):
        for threads in THREADS if round_number == 0 else THREADS[::-1]:
            speak.torch.set_num_threads(threads)
            for r in some:
                wave, _, seconds, _ = speak(r["text"], r["reference_file"], seed_of(speak.config, r["sample_id"], 0))
                table.append({"round": round_number, "threads": threads, "sample_id": r["sample_id"], "seconds": round(seconds, 3), "audio_s": round(len(wave) / speak.rate, 3), "output_audio_hash": samples_hash(wave)})
    write_csv(REPORTS / "xtts_benchmark.csv", table)
    for t in THREADS:
        rows = [r for r in table if r["threads"] == t]
        print(t, "threads: RTF", round(sum(r["seconds"] for r in rows) / sum(r["audio_s"] for r in rows), 3), "distinct outputs per text", [len({r["output_audio_hash"] for r in rows if r["sample_id"] == s["sample_id"]}) for s in some])
    print("outputs equal over all thread counts:", all(len({r["output_audio_hash"] for r in table if r["sample_id"] == s["sample_id"]}) == 1 for s in some), memory())


def worker():
    """Child of `concurrency`: loads the model, then repeats two pilot texts with the asked number of threads."""
    speak, some = Synthesizer(1), [read_csv(PILOT_PLAN)[i] for i in (0, 9)]
    for r in some:
        speak.condition(r["reference_file"])
    print("READY", json.dumps(memory()), flush=True)
    for line in sys.stdin:
        speak.torch.set_num_threads(int(line))
        audio = sum(len(speak(r["text"], r["reference_file"], seed_of(speak.config, r["sample_id"], 0))[0]) for r in some) / speak.rate
        print("DONE", audio, json.dumps(memory()), flush=True)


def concurrency():
    import psutil
    children, table = [], []

    def answer(child, word):
        while line := child.stdout.readline():
            if line.startswith(word):
                return line.split(" ", 2)
        raise SystemExit("a worker stopped")
    try:
        for count, thread_options in ((1, (1, 2, 4)), (2, (1, 2, 3, 6))):
            if psutil.virtual_memory().available < 4.5 * 2 ** 30:
                print("not enough free memory for", count, "processes")
                break
            children.append(subprocess.Popen([sys.executable, "-X", "utf8", "-W", "ignore", __file__, "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
            answer(children[-1], "READY")  # One model is loaded at a time.
            for threads in thread_options:
                start = time.perf_counter()
                for child in children:
                    child.stdin.write(f"{threads}\n")
                    child.stdin.flush()
                results = [answer(child, "DONE") for child in children]
                wall = time.perf_counter() - start
                table.append({"processes": count, "threads_each": threads, "wall_s": round(wall, 2), "audio_s": round(sum(float(r[1]) for r in results), 2), "peak_rss_mib_each": max(json.loads(r[2])["peak_rss_mib"] for r in results), "free_mib": psutil.virtual_memory().available >> 20})
                table[-1]["wall_seconds_per_audio_second"] = round(table[-1]["wall_s"] / table[-1]["audio_s"], 3)
                print(*table[-1].values(), sep=" | ", flush=True)
    finally:
        for child in children:
            child.stdin.close()
            child.wait()
    write_csv(REPORTS / "xtts_concurrency.csv", table)


def pilot():
    import psutil
    config, plan = load_config(), read_csv(PILOT_PLAN)
    start = time.perf_counter()
    speak = Synthesizer(config["runtime"]["threads"])
    load, process, rows, everything = time.perf_counter() - start, psutil.Process(), [], []
    process.cpu_percent()
    begin = time.perf_counter()
    for r in plan:
        tries = attempts(speak, r["sample_id"], r["text"], r["reference_file"], PILOT / "clips")
        everything += tries
        rows.append({**r, "reference_audio_hash": file_hash(ALANIA / r["reference_file"]), "generator": config["model"]["repository"], "model_revision": config["model"]["revision"], **tries[-1], "retry_count": len(tries) - 1})
        print(*[rows[-1].get(k) for k in ("sample_id", "audio_duration", "generation_time", "retry_count", "qc_status", "qc_reasons")], flush=True)
    wall, cpu = time.perf_counter() - begin, process.cpu_percent()
    write_csv(PILOT / "pilot_manifest.csv", rows)
    write_csv(PILOT / "pilot_attempts.csv", everything)
    again = [samples_hash(speak(r["text"], r["reference_file"], r["generation_seed"])[0]) == r["output_audio_hash"] for r in rows[:5]]
    other = [samples_hash(speak(r["text"], r["reference_file"], r["generation_seed"] ^ 1)[0]) != r["output_audio_hash"] for r in rows[:3]]
    official = []  # The high-level entry point computes the latents again, so this also tests the cache.
    g = config["generation"]
    keep = {("max_ref_len" if k == "max_ref_length" else k): v for k, v in g["conditioning"].items()}
    for r in rows[:3]:
        speak.torch.manual_seed(r["generation_seed"])
        found = speak.model.synthesize(r["text"], speaker_wav=str(ALANIA / r["reference_file"]), language=g["language"], **keep, **g["inference"])
        official.append(samples_hash(found["wav"]) == r["output_audio_hash"])
    times, audio = [r["generation_time"] for r in rows if "generation_time" in r], sum(r.get("audio_duration", 0) for r in rows)
    size = sum((ROOT / r["output_file"]).stat().st_size for r in rows if "output_file" in r) / len(rows)
    summary = {
        "clips": len(rows), "passed": sum(r["qc_status"] == "pass" for r in rows), "passed_first_attempt": sum(r["qc_status"] == "pass" and r["retry_count"] == 0 for r in rows), "attempts": len(everything),
        "threads": config["runtime"]["threads"], "model_load_s": round(load, 1), "first_inference_s": times[0], "mean_generation_s": round(statistics.fmean(times), 2), "median_generation_s": round(statistics.median(times), 2),
        "max_generation_s": max(times), "audio_s": round(audio, 1), "real_time_factor": round(sum(times) / audio, 3), "wall_s": round(wall, 1),
        "cpu_percent_of_machine": round(cpu / psutil.cpu_count(), 1), **memory(), "sample_rate_hz": speak.rate, "same_seed_identical": f"{sum(again)}/{len(again)}", "other_seed_differs": f"{sum(other)}/{len(other)}",
        "official_call_identical": f"{sum(official)}/{len(official)}", "mean_file_mib": round(size / 2 ** 20, 3)}
    write_csv(REPORTS / "xtts_pilot_summary.csv", [{"measure": k, "value": v} for k, v in summary.items()])
    print(json.dumps(summary, indent=1))
    listening_form(rows)
    estimate()


def estimate():
    """Production time from all pilot attempts, for the lengths of the planned texts."""
    texts = {r["sample_id"]: r["text"] for r in read_csv(PILOT_PLAN)}
    tries, plan = [r for r in read_csv(PILOT / "pilot_attempts.csv") if r["generation_time"]], read_csv(PLAN)
    slope, start = np.polyfit([len(texts[r["sample_id"]]) for r in tries], [float(r["generation_time"]) for r in tries], 1)
    audio_slope, audio_start = np.polyfit([len(texts[r["sample_id"]]) for r in tries], [float(r["audio_duration"]) for r in tries], 1)
    conditioning = [float(r["conditioning_time"]) for r in tries if float(r["conditioning_time"])]
    lengths, voices = [len(r["test_text"]) for r in plan], len({r["reference_id"] for r in plan})
    minutes = (sum(start + slope * n for n in lengths) + voices * statistics.fmean(conditioning)) / 60
    audio, rate = sum(audio_start + audio_slope * n for n in lengths), len(tries) / len(texts)
    speed = {(int(r["processes"]), int(r["threads_each"])): float(r["wall_seconds_per_audio_second"]) for r in read_csv(REPORTS / "xtts_concurrency.csv")}
    result = {"planned_clips": len(plan), "mean_characters_pilot": round(statistics.fmean(map(len, texts.values())), 1), "mean_characters_plan": round(statistics.fmean(lengths), 1), "pilot_attempts_per_clip": round(rate, 3),
              "conditioning_computed": len(conditioning), "conditioning_mean_s": round(statistics.fmean(conditioning), 3), "expected_audio_minutes": round(audio / 60, 1), "minutes_one_process_no_retries": round(minutes, 1),
              "minutes_one_process_pilot_retry_rate": round(minutes * rate, 1), "minutes_one_process_all_clips_three_attempts": round(minutes * 3, 1),
              "minutes_two_processes_pilot_retry_rate_low": round(minutes * rate * speed[2, 6] / speed[1, 4], 1), "minutes_two_processes_pilot_retry_rate_high": round(minutes * rate * speed[2, 3] / speed[1, 4], 1),
              "disk_mib_at_pilot_retry_rate": round(audio * rate * 24000 * 4 / 2 ** 20)}
    write_csv(REPORTS / "xtts_production_estimate.csv", [{"measure": k, "value": v} for k, v in result.items()])
    print(json.dumps(result, indent=1))


def listening_form(rows):
    import csv
    if LISTENING.exists():
        with LISTENING.open(newline="", encoding="utf-8-sig") as handle:
            if any(r[k] for r in csv.DictReader(handle) for k in HUMAN):
                raise SystemExit("the listening form already has notes; it was not replaced")
    with LISTENING.open("w", newline="", encoding="utf-8-sig") as handle:  # The BOM lets Excel show Turkish letters.
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "expected_text", "reference_id", "generated_audio", "reference_audio", "technical_qc", *HUMAN))
        writer.writerows((r["sample_id"], r["text"], r["reference_id"], r.get("output_file", ""), f"data/raw/alania/{r['reference_file']}", r["qc_status"], *[""] * len(HUMAN)) for r in rows)


def repeat():
    rows = read_csv(PILOT / "pilot_manifest.csv")[:5]
    speak = Synthesizer(load_config()["runtime"]["threads"])
    same = []
    for r in rows:
        wave, _, _, _ = speak(r["text"], r["reference_file"], int(r["generation_seed"]))
        same.append(samples_hash(wave) == r["output_audio_hash"])
    print("identical in a new process:", f"{sum(same)}/{len(same)}")


def read_log(path, config_hash):
    """Finished clips. A line cut off by an interruption is ignored and the clip is redone."""
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                tries = json.loads(line)
            except json.JSONDecodeError:
                continue
            if tries[-1]["generation_config_hash"] == config_hash:
                done[tries[-1]["sample_id"]] = tries
    return done


def manifest_rows(plan, done, config):
    """One row per planned clip. A clip without a passing attempt stays, marked as failed."""
    rows = []
    for r in plan:
        final = done[r["planned_sample_id"]][-1]
        rows.append({"sample_id": r["planned_sample_id"], "pair_id": r["pair_id"], "target_text_id": r["paired_alania_id"], "target_text": r["test_text"], "text_group": r["text_group"],
                     "synthetic_reference_id": r["reference_id"], "synthetic_reference_voice_id": r["voice_id"], "reference_audio_hash": final["reference_audio_hash"], "generator": config["model"]["repository"],
                     "model_revision": config["model"]["revision"], **{k: v for k, v in final.items() if k not in ("sample_id", "attempt", "reference_audio_hash")}, "retry_count": final["attempt"]})
    return rows


def generate():
    config, plan = load_config(), read_csv(PLAN)
    if not config["production_approved"]:
        raise SystemExit("the 400-clip production is not approved yet (configs/xtts_generation.yaml)")
    seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"][PLAN.name]
    if file_hash(PLAN) != seal:
        raise SystemExit("the sealed XTTS plan has changed")
    log = RAW / "generation_log.jsonl"
    done = read_log(log, config["generation_config_hash"])
    todo = [r for r in plan if not (r["planned_sample_id"] in done and all((ROOT / t["output_file"]).exists() for t in done[r["planned_sample_id"]] if "output_file" in t))]
    todo.sort(key=lambda r: (r["reference_id"], r["planned_sample_id"]))  # Clips of one voice follow each other, so its latents are computed once.
    print(f"already done: {len(plan) - len(todo)}, to generate: {len(todo)}", flush=True)
    if todo:
        begin = time.time()
        speak, start = Synthesizer(config["runtime"]["threads"]), time.time()
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write("\n")
            for count, r in enumerate(todo, 1):
                speak.cache = {k: v for k, v in speak.cache.items() if k == r["reference_file"]}
                reference = file_hash(ALANIA / r["reference_file"])
                tries = [{**t, "reference_audio_hash": reference} for t in attempts(speak, r["planned_sample_id"], r["test_text"], r["reference_file"], RAW / "clips")]
                done[r["planned_sample_id"]] = tries
                handle.write(json.dumps(tries, ensure_ascii=False) + "\n")
                handle.flush()
                if count % 20 == 0:
                    print(f"{count}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
        with (RAW / "sessions.jsonl").open("a", encoding="utf-8") as handle:  # Completed sessions only.
            handle.write(json.dumps({"clips": len(todo), "load_s": round(start - begin, 1), "generation_wall_s": round(time.time() - start, 1), **memory()}) + "\n")
    write_csv(MANIFESTS / "xtts_attempts.csv", [t for r in plan for t in done[r["planned_sample_id"]]])
    rows = manifest_rows(plan, done, config)
    write_csv(MANIFEST, rows)
    print(f"passed {sum(r['qc_status'] == 'pass' for r in rows)} of {len(rows)} planned clips; retries {dict(Counter(r['retry_count'] for r in rows))}; failures {[(r['sample_id'], r['qc_reasons']) for r in rows if r['qc_status'] != 'pass']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = {"pilot-plan": pilot_plan, "bench": bench, "concurrency": concurrency, "worker": worker, "pilot": pilot, "estimate": estimate, "repeat": repeat, "generate": generate}
    parser.add_argument("stage", choices=("download", *stages))
    parser.add_argument("--licence-accepted-by-user", action="store_true", help="only after you have read and accepted the CPML")
    args = parser.parse_args()
    if args.stage == "download":
        download(args.licence_accepted_by_user)
    else:
        stages[args.stage]()
