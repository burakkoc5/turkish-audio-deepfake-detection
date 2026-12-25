"""Verify, safely extract and audit the Common Voice Turkish archive.

The archive is downloaded by hand from Mozilla Data Collective and is never changed.
Every tar member is checked before extraction: only regular files of the expected
corpus folder are written. Reading the whole archive also verifies the gzip CRC.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

from data_common import normalize_text, write_csv

ROOT = Path(__file__).resolve().parents[1]
CORPUS = "cv-corpus-28.0-2026-12-04"
LOCALE = "tr"
MAX_BYTES = 12 * 2 ** 30  # Unpacked size guard against a malformed archive.
MEMBER = re.compile(rf"{re.escape(CORPUS)}/{LOCALE}/(clips/[\w.-]+\.mp3|[\w.-]+\.(tsv|md))")
# Official datasheet of dataset cmxnvw4ra00cp06mnuu2euox1, read on 2026-12-22.
DATASHEET = {"clips": 126_887, "speakers": 1_855, "validated": 121_681, "invalidated": 5_089,
             "other": 117, "train": 41_559, "dev": 11_833, "test": 11_878,
             "hours": 135.92, "validated_hours": 130.34}
BUCKETS = ("validated", "invalidated", "other")


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 2 ** 20):
            digest.update(block)
    return digest.hexdigest()


def extract(archive, target):
    """Extract into a new folder, then rename, so a partial run is never mistaken for a full one."""
    final = target / CORPUS
    if final.exists():
        return None
    staging = target / (CORPUS + ".partial")
    if staging.exists():
        shutil.rmtree(staging)  # Only ever created by this function.
    files, total, seen = 0, 0, set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            if not member.isreg() or not MEMBER.fullmatch(member.name):
                raise ValueError(f"unexpected archive member: {member.name[:120]!r}")
            if member.name.lower() in seen:
                raise ValueError("duplicate archive member")
            seen.add(member.name.lower())
            total += member.size
            if total > MAX_BYTES:
                raise ValueError("archive is larger than the unpacked size guard")
            output = staging / PurePosixPath(member.name).relative_to(CORPUS)
            output.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, output.open("xb") as sink:
                shutil.copyfileobj(source, sink, 2 ** 20)
            if output.stat().st_size != member.size:
                raise OSError("extracted size differs from the archive")
            files += 1
    staging.replace(final)
    return {"files": files, "unpacked_bytes": total}


def read_tsv(path):
    # Common Voice does not quote fields, so a quote mark is ordinary text.
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows = list(reader)
    malformed = sum(None in r or None in r.values() for r in rows)
    return rows, reader.fieldnames, malformed


def audit(folder):
    clips = {p.name: p.stat().st_size for p in (folder / "clips").iterdir()}
    durations = {}
    for row in read_tsv(folder / "clip_durations.tsv")[0]:
        durations[row["clip"]] = int(row["duration[ms]"]) / 1000
    tables, report = {}, {"files": {}}
    for name in (*BUCKETS, "train", "dev", "test"):
        rows, fields, malformed = read_tsv(folder / f"{name}.tsv")
        tables[name] = rows
        report["files"][name] = {"rows": len(rows), "malformed_rows": malformed, "fields": fields}
    everything = [r for name in BUCKETS for r in tables[name]]
    valid = tables["validated"]
    paths = Counter(r["path"] for r in everything)
    texts = Counter(normalize_text(r["sentence"]) for r in valid)
    pairs = Counter((r["client_id"], normalize_text(r["sentence"])) for r in valid)
    listed = set(paths)
    speakers = {name: {r["client_id"] for r in tables[name]} for name in tables}
    report.update({
        "clip_files": len(clips), "empty_clip_files": sum(s == 0 for s in clips.values()),
        "listed_paths": len(listed), "duplicate_paths": sum(c - 1 for c in paths.values()),
        "listed_but_missing": len(listed - set(clips)), "files_not_listed": len(set(clips) - listed),
        "without_duration": len(listed - set(durations)),
        "hours": round(sum(durations.get(p, 0) for p in listed) / 3600, 2),
        "validated_hours": round(sum(durations.get(r["path"], 0) for r in valid) / 3600, 2),
        "speakers_all": len(set().union(*(speakers[b] for b in BUCKETS))),
        "speakers_validated": len(speakers["validated"]),
        "validated_unique_sentences": len({r["sentence"] for r in valid}),
        "validated_unique_normalized_texts": len(texts),
        "validated_clips_repeating_a_text": sum(c - 1 for c in texts.values()),
        "same_speaker_same_text_repeats": sum(c - 1 for c in pairs.values()),
        "empty_values_validated": {f: sum(not (r[f] or "").strip() for r in valid)
                                   for f in report["files"]["validated"]["fields"]},
        "official_split_speaker_overlap": {
            f"{a}-{b}": len(speakers[a] & speakers[b])
            for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}})
    measured = {"clips": len(everything), "speakers": report["speakers_all"],
                **{k: len(tables[k]) for k in tables},
                "hours": report["hours"], "validated_hours": report["validated_hours"]}
    report["datasheet_check"] = {k: {"datasheet": v, "measured": measured[k],
                                     "match": abs(v - measured[k]) < 0.011}
                                 for k, v in DATASHEET.items()}
    return report, valid, clips, durations


def candidates(valid, clips, durations):
    """Local manifest of usable validated clips. Client IDs become per-corpus numbers."""
    ids = {c: f"cv{n:05d}" for n, c in enumerate(sorted({r["client_id"] for r in valid}))}
    rows, seen = [], set()
    for r in valid:
        text = normalize_text(r["sentence"])
        if (r["path"] in seen or not text or not r["client_id"] or not clips.get(r["path"])
                or not durations.get(r["path"])):
            continue
        seen.add(r["path"])
        rows.append({"id": Path(r["path"]).stem, "path": r["path"], "speaker": ids[r["client_id"]],
                     "duration": durations[r["path"]], "sentence_id": r["sentence_id"],
                     "sentence": r["sentence"], "normalized_text": text,
                     "up_votes": r["up_votes"], "down_votes": r["down_votes"],
                     "gender": r["gender"], "age": r["age"], "file_bytes": clips[r["path"]]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=ROOT / "data" / "raw" / "common_voice")
    parser.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")
    args = parser.parse_args()
    archives = sorted(args.folder.glob("*.tar.gz"))
    if len(archives) != 1:
        raise SystemExit(f"Expected one .tar.gz in the Common Voice folder, found {len(archives)}.")
    args.manifests.mkdir(parents=True, exist_ok=True)
    record_path = args.manifests / "common_voice_archive.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    size = archives[0].stat().st_size
    if record.get("bytes") != size or "extraction" not in record:
        digest = sha256_of(archives[0])
        if record.get("sha256", digest) != digest:
            raise SystemExit("The archive changed since it was recorded.")
        record.update({"file": archives[0].name, "bytes": size, "sha256": digest})
        print("sha256", digest, flush=True)
        extracted = extract(archives[0], args.folder)
        if extracted is None and "extraction" not in record:
            raise SystemExit("An extracted folder exists without a record; check it by hand.")
        record["extraction"] = extracted or record["extraction"]
        record_path.write_text(json.dumps(record, indent=2))
    report, valid, clips, durations = audit(args.folder / CORPUS / LOCALE)
    rows = candidates(valid, clips, durations)
    report["usable_validated_clips"] = len(rows)
    write_csv(args.manifests / "common_voice_candidates.csv", rows)
    (args.manifests / "common_voice_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"archive": record, **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
