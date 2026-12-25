"""Reproducible Turkish MMS-TTS candidates on CPU.

    pilot      20 fixed sentences, timing, repeatability and tokenizer checks
    select     choose Common Voice sentences for synthesis (needs text_groups.csv)
    generate   resumable synthesis of the selected texts

Clips are saved as 32-bit float WAV at the native rate, exactly as the model returns
them. No MP3 coding, level change or trimming is applied here.
Model: facebook/mms-tts-tur, CC BY-NC 4.0 (non-commercial).
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
import unicodedata

import numpy as np
import soundfile as sf

from data_common import measure, normalize_text, read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/mms-tts-tur"
REVISION = "7e364479c307f06733ca865b0a5269e0209cf82d"
WEIGHTS_SHA256 = "927a00f1d0a3b3ae41ddd8f0d196be8343ceb2a13599cd6e84ef7e882ca58525"
MODEL_DIR = ROOT / "artifacts" / "models" / "mms-tts-tur"
PILOT = ROOT / "data" / "pilot" / "mms"
CLIPS = ROOT / "data" / "raw" / "mms" / "clips"
LOG = ROOT / "data" / "raw" / "mms" / "generation_log.jsonl"
MANIFESTS = ROOT / "data" / "manifests"
TEXTS = MANIFESTS / "mms_texts.csv"
MANIFEST = MANIFESTS / "mms_candidates.csv"
SEED = 42
MIN_CHARS, MAX_CHARS = 20, 109  # Region shared by Common Voice and Alania.
WORKERS = 5                     # One thread each; about 0.9 GB RAM per process.

PILOT_TEXTS = [
    "Merhaba, nasılsınız?",
    "Dün akşam eve geç geldim.",
    "Işığı kapatmayı unutma!",
    "İstanbul'da hava bugün çok güzel.",
    "Çocuklar bahçede neşeyle oynuyor.",
    "Düdük sesini duyunca herkes durdu.",
    "Öğretmenimiz yarın gelmeyecekmiş.",
    "Şu ağacın gölgesinde biraz dinlenelim mi?",
    "Kâğıt, kalem ve defter almayı unutmuşum.",
    "Üzgünüm, aradığınız kişiye şu anda ulaşılamıyor.",
    "Yağmur yağınca sokaklar bir anda boşaldı.",
    "Bu kitabı okudun mu, yoksa filmini mi izledin?",
    "Ne kadar da güzel bir manzara; insan bakmaya doyamıyor!",
    "Toplantı saat on dörtte başlayacak ve yaklaşık iki saat sürecek.",
    "Dedem, gençliğinde Erzurum'dan Ankara'ya trenle gidip gelirmiş.",
    "Eğer erken çıkarsak, trafiğe yakalanmadan havaalanına varabiliriz.",
    "Bilim insanları, iklim değişikliğinin etkilerini uzun süredir araştırıyor.",
    "Annem mutfakta yemek yaparken babam da salonda gazetesini okuyordu.",
    "Müzenin üst katında, Osmanlı döneminden kalma el yazmaları ve haritalar sergileniyor.",
    "Köyün girişindeki eski taş köprü, geçen yılki büyük selden sonra aslına uygun olarak onarıldı.",
]
PROBE_TEXTS = ["5 kilo elma", "2026 yılında", "TBMM", "Wi-Fi", "taxi", "%20 indirim", "IŞIK",
               "İstanbul", "düdük", "e-posta", "Türkiye’nin", "café"]


def synthesis_text(text):
    """Turkish lower case; keep vocabulary marks (' and -); other punctuation is a space."""
    text = unicodedata.normalize("NFC", text or "").replace("\u2019", "'")
    text = text.replace("I", "ı").replace("İ", "i").lower()
    return " ".join("".join(c if c.isalnum() or c in "'-" else " " for c in text).split())


def unsupported(text, vocabulary):
    """Characters the tokenizer would drop silently, and digits, whose reading is undefined."""
    return sorted({c for c in text if c not in vocabulary or c.isdigit()})


def text_id(normalized):
    return "txt_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def sample_seed(sample_id):
    digest = hashlib.sha256(f"{MODEL_ID}|{REVISION}|{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def encode(tokenizer, text):
    """Token IDs with a blank between all characters, as in the original MMS recipe.

    `tokenizer(text)` is not used: 'd' is also this model's padding token, so the
    library splits the text at 'd' and loses blanks when a text starts or ends with
    'd' or contains 'dd'. Calling the tokenizer's own steps avoids that split.
    """
    return tokenizer.convert_tokens_to_ids(tokenizer._tokenize(text))


def download_model():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if not (MODEL_DIR / "model.safetensors").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR,
                          allow_patterns=["*.json", "README.md", "model.safetensors"])
    digest = hashlib.sha256((MODEL_DIR / "model.safetensors").read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise SystemExit("Model weights do not match the pinned revision.")


class Synthesizer:
    def __init__(self, threads):
        import torch
        import transformers
        transformers.logging.set_verbosity_error()
        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = transformers.VitsModel.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=True).eval()
        self.rate = self.model.config.sampling_rate
        self.vocabulary = set(self.tokenizer.get_vocab())

    def __call__(self, text, seed):
        bad = unsupported(text, self.vocabulary)
        if bad or not text:
            raise ValueError(f"unsupported characters: {bad}")
        ids = self.torch.tensor([encode(self.tokenizer, text)])
        self.torch.manual_seed(seed)
        start = time.perf_counter()
        with self.torch.inference_mode():
            wave = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids)).waveform[0]
        return wave.numpy().astype(np.float32), time.perf_counter() - start


def quality(path, normalized):
    """Technical checks only. Passing does not mean that the speech was listened to."""
    try:
        m = measure(path)
    except Exception as error:
        return {}, f"unreadable:{type(error).__name__}"
    samples = sf.read(str(path), dtype="float32")[0]
    m["samples_at_or_above_full_scale"] = int((np.abs(samples) >= 1).sum())
    rate = len(normalized) / m["active_speech_s_40db"]
    reasons = [name for name, bad in (
        ("too_short", m["measured_duration_s"] < 0.5), ("near_silent", m["rms_dbfs"] < -50),
        ("clipping", m["samples_at_or_above_full_scale"] > 0),
        ("implausible_rate", not 5 <= rate <= 30),
        ("long_edge_silence", max(m["leading_silence_s_40db"], m["trailing_silence_s_40db"]) > 1.5),
    ) if bad]
    return m, ";".join(reasons)


def audio_sha256(path):
    """Hash of the samples only. A float WAV header holds a time stamp, so file hashes differ."""
    return hashlib.sha256(sf.read(str(path), dtype="float32")[0].tobytes()).hexdigest()


def save_wave(path, wave, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    sf.write(str(temporary), wave, rate, format="WAV", subtype="FLOAT")
    temporary.replace(path)


def pilot(target):
    import psutil
    process = psutil.Process()
    before = process.memory_info().rss
    start = time.perf_counter()
    speak = Synthesizer(threads=1)
    load_seconds = time.perf_counter() - start
    rows, first = [], None
    process.cpu_percent()
    for index, raw in enumerate(PILOT_TEXTS):
        text, normalized = synthesis_text(raw), normalize_text(raw)
        sample = f"mms_pilot_{index:02d}"
        wave, seconds = speak(text, sample_seed(sample))
        first = first if first is not None else seconds
        again, _ = speak(text, sample_seed(sample))
        other, _ = speak(text, sample_seed(sample) ^ 1)
        path = PILOT / f"{sample}.wav"
        save_wave(path, wave, speak.rate)
        measured, reason = quality(path, normalized)
        rows.append({
            "sample_id": sample, "text": raw, "synthesis_text": text, "seed": sample_seed(sample),
            "dropped_marks": "".join(sorted({c for c in raw if not c.isalnum() and c not in " '-"})),
            "library_tokenizer_differs": speak.tokenizer(text)["input_ids"] != encode(speak.tokenizer, text),
            "same_seed_identical": bool(np.array_equal(wave, again)),
            "other_seed_differs": not np.array_equal(wave, other),
            "generation_time_s": round(seconds, 4), "rtf": round(seconds * speak.rate / len(wave), 4),
            **measured, "quality_control_status": "fail" if reason else "pass", "exclusion_reason": reason})
    cpu = process.cpu_percent()
    write_csv(PILOT / "pilot_measurements.csv", rows)
    times = [r["generation_time_s"] for r in rows]
    audio = sum(r["measured_duration_s"] for r in rows)
    result = {
        "model": MODEL_ID, "revision": REVISION, "threads": 1, "sample_rate_hz": speak.rate,
        "model_load_s": round(load_seconds, 2), "first_inference_s": round(first, 3),
        "mean_inference_s": round(statistics.fmean(times), 3),
        "median_inference_s": round(statistics.median(times), 3),
        "rtf_total": round(sum(times) / audio, 4), "audio_s": round(audio, 1),
        "process_cpu_percent_of_one_core": round(cpu, 1),
        "rss_before_mib": round(before / 2 ** 20), "rss_after_mib": round(process.memory_info().rss / 2 ** 20),
        "passed": sum(r["quality_control_status"] == "pass" for r in rows), "clips": len(rows),
        "same_seed_identical": sum(r["same_seed_identical"] for r in rows),
        "other_seed_differs": sum(r["other_seed_differs"] for r in rows),
        "library_tokenizer_differs": sum(r["library_tokenizer_differs"] for r in rows),
        "tokenizer_probe": {t: {"synthesis_text": synthesis_text(t),
                                "unsupported": unsupported(synthesis_text(t), speak.vocabulary)}
                            for t in PROBE_TEXTS},
        "estimate_minutes_for_target": round(target * statistics.fmean(times) / WORKERS / 60, 1)}
    (PILOT / "pilot_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def select(target):
    """One text per near-duplicate group, balanced to the length profile of usable real texts."""
    if TEXTS.exists():
        if len(read_csv(TEXTS)) != target:
            raise SystemExit("A different text selection already exists; refusing to replace it.")
        return
    vocabulary = set(json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8")))
    groups = {r["normalized_text"]: r for r in read_csv(MANIFESTS / "text_groups.csv")}
    real = defaultdict(list)
    for row in read_csv(MANIFESTS / "common_voice_candidates.csv"):
        real[row["normalized_text"]].append(row)
    alania_groups = {g["text_group"] for g in groups.values() if int(g["alania_clips"])}
    reasons, by_group = Counter(), defaultdict(list)
    for normalized, rows in real.items():
        if not MIN_CHARS <= len(normalized) <= MAX_CHARS:
            reasons["outside_length_region"] += 1
        elif len({synthesis_text(r["sentence"]) for r in rows}) != 1:
            reasons["ambiguous_spelling"] += 1
        elif unsupported(synthesis_text(rows[0]["sentence"]), vocabulary):
            reasons["unsupported_characters"] += 1
        elif any(w.isupper() and len(w) > 1 for w in rows[0]["sentence"].split()):
            reasons["possible_abbreviation"] += 1
        elif groups[normalized]["text_group"] in alania_groups:
            reasons["near_duplicate_of_alania_text"] += 1
        else:
            by_group[groups[normalized]["text_group"]].append(normalized)
    rng = random.Random(SEED)
    bins = defaultdict(list)
    for group in sorted(by_group):
        text = rng.choice(sorted(by_group[group]))
        bins[len(text) // 10].append((text, group))
    reasons["other_member_of_near_duplicate_group"] = sum(len(v) - 1 for v in by_group.values())
    total = sum(map(len, bins.values()))
    exact = {b: target * len(v) / total for b, v in bins.items()}
    quota = {b: int(x) for b, x in exact.items()}
    for b in sorted(exact, key=lambda b: (quota[b] - exact[b], b))[:target - sum(quota.values())]:
        quota[b] += 1
    rows = []
    for b in sorted(bins):
        for normalized, group in rng.sample(bins[b], quota[b]):
            linked = real[normalized]
            identity = text_id(normalized)
            rows.append({
                "sample_id": "mms_" + identity[4:], "source_text_id": identity, "text_group": group,
                "text": linked[0]["sentence"], "synthesis_text": synthesis_text(linked[0]["sentence"]),
                "normalized_text": normalized, "text_length": len(normalized),
                "seed": sample_seed("mms_" + identity[4:]), "linked_real_clips": len(linked),
                "linked_real_ids": ";".join(r["id"] for r in linked)})
    if len({r["sample_id"] for r in rows}) != target or len({r["seed"] for r in rows}) != target:
        raise SystemExit("Sample IDs or seeds are not unique.")
    write_csv(TEXTS, rows)
    print(json.dumps({"unique_real_texts": len(real), "not_eligible": reasons, "eligible_groups": total,
                      "selected": len(rows), "per_10_characters": quota}, indent=2, ensure_ascii=False))


SPEAK = None


def start_worker():
    global SPEAK
    SPEAK = Synthesizer(threads=1)


def produce(row):
    path = CLIPS / f"{row['sample_id']}.wav"
    base = {"sample_id": row["sample_id"], "model_revision": REVISION, "seed": int(row["seed"]),
            "synthesis_text": row["synthesis_text"]}
    try:
        wave, seconds = SPEAK(row["synthesis_text"], int(row["seed"]))
        if not len(wave) or not np.isfinite(wave).all():
            return {**base, "quality_control_status": "fail", "exclusion_reason": "empty_or_non_finite"}
        save_wave(path, wave, SPEAK.rate)
    except Exception as error:
        return {**base, "quality_control_status": "fail",
                "exclusion_reason": f"generation_error:{type(error).__name__}"}
    measured, reason = quality(path, row["normalized_text"])
    return {**base, "sample_rate": SPEAK.rate, "duration": round(len(wave) / SPEAK.rate, 4),
            "generation_time": round(seconds, 4),
            "samples_at_or_above_full_scale": measured.get("samples_at_or_above_full_scale"),
            "quality_control_status": "fail" if reason else "pass", "exclusion_reason": reason}


def read_log():
    """Finished records. A line cut off by an interruption is ignored and redone."""
    done = {}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record["model_revision"] == REVISION:
                done[record["sample_id"]] = record
    return done


def generate():
    texts, done = read_csv(TEXTS), read_log()
    todo = [r for r in texts if not (
        r["sample_id"] in done and done[r["sample_id"]]["seed"] == int(r["seed"])
        and done[r["sample_id"]]["synthesis_text"] == r["synthesis_text"]
        and ((CLIPS / f"{r['sample_id']}.wav").exists() or "duration" not in done[r["sample_id"]]))]
    print(f"already done: {len(texts) - len(todo)}, to generate: {len(todo)}", flush=True)
    start = time.time()
    if todo:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as log, \
                ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
            log.write("\n")  # Separates new records from a possible cut-off line.
            for count, future in enumerate(as_completed([pool.submit(produce, r) for r in todo]), 1):
                record = future.result()
                done[record["sample_id"]] = record
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                if count % 250 == 0:
                    print(f"{count}/{len(todo)} ({time.time() - start:.0f} s)", flush=True)
    rows = []
    for row in texts:
        path, record = CLIPS / f"{row['sample_id']}.wav", done[row["sample_id"]]
        rows.append({**row, "generator": MODEL_ID, "file": f"clips/{path.name}",
                     **{k: v for k, v in record.items() if k not in row and k != "file_sha256"},
                     "audio_sha256": audio_sha256(path) if path.exists() else ""})
    write_csv(MANIFEST, rows)
    status = Counter(done[r["sample_id"]]["quality_control_status"] for r in texts)
    reasons = Counter(done[r["sample_id"]]["exclusion_reason"] or "none" for r in texts)
    print(f"status {dict(status)}, reasons {dict(reasons)}, wall time {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "select", "generate"))
    parser.add_argument("--target", type=int, default=2000)
    args = parser.parse_args()
    download_model()
    if args.stage == "pilot":
        pilot(args.target)
    elif args.stage == "select":
        select(args.target)
    else:
        generate()


if __name__ == "__main__":
    main()
