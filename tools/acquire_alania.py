"""Resumable, budget-capped acquisition of Alania `cc-by` candidates.

Stages (each is skipped when its output exists):
  1. scan    metadata of one random row group in every file; no audio
  2. select  row groups spread over the file order, then candidate clips
  3. fetch   clean `audio` of the selected row groups; `audio_channel` is never read

The pool has two equal parts. `natural` is a uniform random sample of eligible rows
and keeps the corpus distribution. `coverage` balances duration,
text source and speaking style, and prefers voices that are used least.

Data: Alania Turkish Synthetic Speech by PatientDesk AI, CC BY 4.0
https://huggingface.co/datasets/cloud0day3/alania-synthetic-speech-tr
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import threading
import time
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from data_common import normalize_text, write_csv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "alania"
CLIPS = RAW / "clips"
SCAN_PARTS = RAW / "scan"
LEDGER = RAW / "transfer_ledger.json"
MANIFESTS = ROOT / "data" / "manifests"
CONTEXT = MANIFESTS / "alania_context.parquet"
SELECTION = MANIFESTS / "alania_selection.json"
CANDIDATES = MANIFESTS / "alania_candidates.csv"
EXTRA = MANIFESTS / "alania_candidates_extra.csv"  # Later extension; the first pool is unchanged.
EXTRA_SELECTION = MANIFESTS / "alania_extra_selection.json"

REPO = "cloud0day3/alania-synthetic-speech-tr"
REVISION = "4a29ebb01dbd988b4c7e38d255c8b8afd28d0287"
N_FILES = 655
SEED = 42
BUDGET = 10_000_000_000
EARLIER_TRANSFER = 214_800_000  # Pilot and schema reads, rounded up.
WORKERS = 8
META = ["id", "text", "text_spoken", "duration", "voice_id", "voice_type", "gender",
        "voice_description", "render_mode", "instruction", "style", "text_source",
        "text_category", "text_doc_id", "text_source_url", "qc_cer", "qc_utmos",
        "qc_speaker_sim", "qc_f0_median", "generator", "postfilter", "seed", "cfg",
        "timesteps", "license"]
# Finer below 6 s, where the Common Voice datasheet puts most real clips (mean 3.86 s).
DURATION_EDGES = (2, 3, 4, 5, 6, 8, 11)
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Persistent byte budget. Bytes are booked before each request, so a crash
    or a failed attempt can only overstate the transfer."""

    def __init__(self, path, limit):
        self.path, self.limit, self.lock = path, limit, threading.Lock()
        self.used = (json.loads(path.read_text())["booked_bytes"] if path.exists()
                     else EARLIER_TRANSFER)

    def book(self, count):
        with self.lock:
            if self.used + count > self.limit:
                raise BudgetExceeded(f"{self.used} bytes used, {count} more requested")
            self.used += count
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".part")
            temporary.write_text(json.dumps({"booked_bytes": self.used, "limit": self.limit}))
            for attempt in range(5):  # Windows may briefly lock a fresh file.
                try:
                    temporary.replace(self.path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)


class RemoteFile(io.RawIOBase):
    """Seekable remote file. The redirect target is resolved once and reused."""

    def __init__(self, name, ledger):
        self.origin = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        self.ledger, self.pos, self.target = ledger, 0, None
        _, headers = self._get(0, 1)
        self.size = int(headers["Content-Range"].split("/")[1])

    def _get(self, start, count):
        for attempt in range(6):
            request = urllib.request.Request(self.target or self.origin, headers={
                "Range": f"bytes={start}-{start + count - 1}", "User-Agent": "python-urllib"})
            self.ledger.book(count)
            wait = 2 ** attempt
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise RuntimeError("server ignored the range request")
                    data = response.read(count)
                    if len(data) != count:
                        raise OSError("short read")
                    self.target = response.geturl()
                    return data, response.headers
            except urllib.error.HTTPError as error:
                if error.code not in (403, 408, 429, 500, 502, 503, 504) or attempt == 5:
                    raise
                self.target = None  # The signed address may have expired.
                retry = error.headers.get("Retry-After", "")
                wait = max(wait, min(int(retry), 300)) if retry.isdigit() else wait
            except OSError:
                if attempt == 5:
                    raise
            time.sleep(wait)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, count=-1):
        available = max(self.size - self.pos, 0)
        count = available if count is None or count < 0 else min(count, available)
        if not count:
            return b""
        data, _ = self._get(self.pos, count)
        self.pos += count
        return data


def file_name(shard):
    return f"data/cc-by/train-{shard:05d}.parquet"


def scan_one(shard, ledger):
    part = SCAN_PARTS / f"{shard:05d}.parquet"
    if part.exists():
        return
    parquet = pq.ParquetFile(RemoteFile(file_name(shard), ledger))
    group = random.Random(f"{SEED}-group-{shard}").randrange(parquet.metadata.num_row_groups)
    table = parquet.read_row_group(group, columns=META)
    info = parquet.metadata.row_group(group)
    audio = next(info.column(i).total_compressed_size for i in range(info.num_columns)
                 if info.column(i).path_in_schema == "audio.bytes")
    size = table.num_rows
    for name, value in (("shard", [shard] * size), ("row_group", [group] * size),
                        ("row_in_group", list(range(size))),
                        ("group_audio_bytes", [audio] * size)):
        table = table.append_column(name, pa.array(value, pa.int64()))
    temporary = part.with_suffix(".tmp")
    pq.write_table(table.replace_schema_metadata(None), temporary)
    temporary.replace(part)


def run_parallel(function, items, label):
    """Run all items. On a budget stop, finished items stay valid and are kept."""
    stopped, done, start = None, 0, time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        for future in [pool.submit(function, item) for item in items]:
            try:
                future.result()
                done += 1
                if done % 25 == 0:
                    print(f"{label}: {done}/{len(items)} ({time.time() - start:.0f} s)", flush=True)
            except BudgetExceeded as error:
                stopped = error
    print(f"{label}: {done}/{len(items)} finished", "| BUDGET STOP" if stopped else "", flush=True)
    return stopped is None


def scan(ledger):
    if CONTEXT.exists():
        return
    SCAN_PARTS.mkdir(parents=True, exist_ok=True)
    if not run_parallel(lambda s: scan_one(s, ledger), range(N_FILES), "scan"):
        raise SystemExit("Budget ended during the metadata scan.")
    table = pa.concat_tables([pq.read_table(SCAN_PARTS / f"{s:05d}.parquet")
                              for s in range(N_FILES)], promote_options="permissive")
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    temporary = CONTEXT.with_suffix(".tmp")
    pq.write_table(table, temporary)
    temporary.replace(CONTEXT)


def duration_bin(seconds):
    return sum(seconds >= edge for edge in DURATION_EDGES)


def is_eligible(row):
    return bool(row["voice_id"] and row["voice_type"] == "designed-identity"
                and row["duration"] and normalize_text(row["text_spoken"])
                and SAFE_ID.fullmatch(row["id"] or ""))


def choose_clips(rows, target):
    """Return [(row, component)]. Deterministic for a fixed input order."""
    rng = random.Random(SEED)
    pool = [row for row in rows if is_eligible(row)]
    rng.shuffle(pool)
    texts, ids, unique = set(), set(), []
    for row in pool:
        key = normalize_text(row["text_spoken"])
        if key not in texts and row["id"] not in ids:
            texts.add(key)
            ids.add(row["id"])
            unique.append(row)
    half = target // 2
    chosen = [(row, "natural") for row in unique[:half]]
    usage = Counter(row["voice_id"] for row, _ in chosen)
    strata = defaultdict(list)
    for row in unique[half:]:
        strata[(duration_bin(row["duration"]), row["text_source"], row["render_mode"])].append(row)
    while len(chosen) < target and strata:
        for key in sorted(strata):
            if len(chosen) == target:
                break
            members = strata[key]
            index = min(range(len(members)), key=lambda i: usage[members[i]["voice_id"]])
            row = members.pop(index)
            usage[row["voice_id"]] += 1
            chosen.append((row, "coverage"))
            if not members:
                del strata[key]
    return chosen


def select(target, groups):
    if SELECTION.exists():
        saved = json.loads(SELECTION.read_text(encoding="utf-8"))
        if (saved["target"], saved["groups"]) != (target, groups):
            raise SystemExit("A different selection already exists; refusing to replace it.")
        return
    rng = random.Random(SEED)
    # One file from each equal slice of the file order. Content is not consulted.
    shards = {rng.randrange(i * N_FILES // groups, (i + 1) * N_FILES // groups)
              for i in range(groups)}
    rows = [row for row in pq.read_table(CONTEXT).to_pylist() if row["shard"] in shards]
    chosen = choose_clips(rows, target)
    manifest = []
    for row, component in chosen:
        manifest.append(manifest_row(row, component))
    manifest.sort(key=lambda r: (r["shard"], r["row_in_group"]))
    write_csv(CANDIDATES, manifest)
    SELECTION.write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "config": "cc-by", "seed": SEED, "target": target,
        "groups": groups, "selected": len(manifest), "shards": sorted(shards),
        "rows_in_groups": len(rows), "eligible_rows": sum(map(is_eligible, rows)),
        "duration_edges_s": DURATION_EDGES,
        "planned_audio_bytes": sum({r["shard"]: r["group_audio_bytes"] for r in rows}.values()),
        "components": Counter(r["component"] for r in manifest)}, indent=2), encoding="utf-8")


def manifest_row(row, component):
    return {"id": row["id"], "component": component, "file": f"clips/{row['id']}.flac",
            "source_file": file_name(row["shard"]),
            **{k: row[k] for k in ("shard", "row_group", "row_in_group")},
            **{k: row[k] for k in META if k != "id"},
            "normalized_text": normalize_text(row["text_spoken"])}


def choose_extra(rows, deficit, target, groups, usage):
    """Fill the matching cells that lack synthetic clips most; return chosen rows.

    `deficit` maps (seconds, characters // 10) to missing clips and `usage` counts the
    clips a voice already has. One file is taken from each slice of the file order.
    """
    by_shard = defaultdict(list)
    for row in rows:
        row["cell"] = (int(row["duration"]), len(normalize_text(row["text_spoken"])) // 10)
        if deficit.get(row["cell"], 0) > 0:
            by_shard[row["shard"]].append(row)
    slices = [[s for s in range(i * N_FILES // groups, (i + 1) * N_FILES // groups) if s in by_shard]
              for i in range(groups)]
    shards = {max(part, key=lambda s: (len(by_shard[s]), -s)) for part in slices if part}
    cells, chosen, left, usage = defaultdict(list), [], Counter(deficit), Counter(usage)
    for shard in sorted(shards):
        for row in by_shard[shard]:
            cells[row["cell"]].append(row)
    while len(chosen) < target and cells:
        key = max(sorted(cells), key=lambda k: left[k])
        row = min(cells[key], key=lambda r: (usage[r["voice_id"]], r["id"]))
        cells[key].remove(row)
        if not cells[key]:
            del cells[key]
        usage[row["voice_id"]] += 1
        left[key] -= 1
        chosen.append(row)
    return chosen


def select_extra(target, groups):
    if EXTRA.exists():
        return
    import analyze_datasets as base
    from matching_simulation import CAP, capped
    real, fake = base.load()
    base.add_measurements(real, MANIFESTS / "common_voice_audio.csv")
    base.add_measurements(fake, MANIFESTS / "alania_audio.csv")
    grid = lambda r: (int(r["trimmed_duration"]), r["text_chars"] // 10)
    region = lambda c: 1 <= c[0] < 7 and 2 <= c[1] <= 10
    real = capped([r for r in real if r["usable"] and r["sample_rate_hz"] != 44100
                   and region(grid(r))], CAP, random.Random(SEED))
    texts = defaultdict(set)
    for row in real:
        texts[grid(row)].add(row["normalized_text"])
    supply = Counter(grid(r) for r in fake if r["usable"])
    deficit = {c: len(t) - supply[c] for c, t in texts.items() if len(t) > supply[c]}
    known_ids = {r["id"] for r in fake}
    # Exact texts of all three sources are excluded; near matches are checked by text_groups.py.
    seen = {r["normalized_text"] for r in fake} | {
        r["normalized_text"] for r in base.read_csv(MANIFESTS / "mms_texts.csv")}
    used_shards = set(json.loads(SELECTION.read_text(encoding="utf-8"))["shards"])
    rows = []
    for row in pq.read_table(CONTEXT).to_pylist():
        text = normalize_text(row["text_spoken"]) if is_eligible(row) else ""
        if (text and row["shard"] not in used_shards and row["id"] not in known_ids and text not in seen
                and 1 <= row["duration"] < 7 and 20 <= len(text) <= 109):
            seen.add(text)
            rows.append(row)
    chosen = choose_extra(rows, deficit, target, groups, Counter(r["voice_id"] for r in fake))
    manifest = sorted((manifest_row(r, "extension") for r in chosen),
                      key=lambda r: (r["shard"], r["row_in_group"]))
    size = {r["shard"]: r["group_audio_bytes"] for r in chosen}
    write_csv(EXTRA, manifest)
    summary = {"decision": "D21", "revision": REVISION, "seed": SEED, "target": target,
               "selected": len(manifest), "shards": sorted(size), "planned_audio_bytes": sum(size.values()),
               "voices": len({r["voice_id"] for r in manifest}),
               "deficit_cells": [{"seconds": c[0], "characters": c[1] * 10, "missing": n,
                                  "selected": sum(r["cell"] == c for r in chosen)}
                                 for c, n in sorted(deficit.items())]}
    EXTRA_SELECTION.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print({k: v for k, v in summary.items() if k not in ("shards", "deficit_cells")})


def fetch_group(shard, rows, ledger):
    missing = [r for r in rows if not (CLIPS / f"{r['id']}.flac").exists()]
    if not missing:
        return
    parquet = pq.ParquetFile(RemoteFile(file_name(shard), ledger))
    # Row IDs are read again to prove that audio and metadata still line up.
    table = parquet.read_row_group(rows[0]["row_group"], columns=["id", "audio.bytes"])
    ids, audio = table.column("id").to_pylist(), table.column("audio")
    for row in missing:
        if ids[row["row_in_group"]] != row["id"]:
            raise RuntimeError(f"row mismatch in file {shard}")
        data = audio[row["row_in_group"]].as_py()["bytes"]
        if not data or data[:4] != b"fLaC":
            raise RuntimeError(f"unexpected audio container for {row['id']}")
        final = CLIPS / f"{row['id']}.flac"
        temporary = final.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(final)


def fetch(ledger, manifest=CANDIDATES):
    from data_common import read_csv
    CLIPS.mkdir(parents=True, exist_ok=True)
    by_shard = defaultdict(list)
    for row in read_csv(manifest):
        row["row_group"], row["row_in_group"] = int(row["row_group"]), int(row["row_in_group"])
        by_shard[int(row["shard"])].append(row)
    order = sorted(by_shard)
    random.Random(SEED).shuffle(order)  # A budget stop then leaves no file-order gap.
    run_parallel(lambda s: fetch_group(s, by_shard[s], ledger), order, "fetch")
    wanted = {r["id"] for rows in by_shard.values() for r in rows}
    have = {p.stem for p in CLIPS.glob("*.flac")}
    known = {r["id"] for path in (CANDIDATES, EXTRA) if path.exists() for r in read_csv(path)}
    print(f"clips: {len(wanted & have)}/{len(wanted)}, unexpected files: {len(have - known)}, "
          f"booked: {ledger.used / 1e9:.3f} GB of {ledger.limit / 1e9:.0f} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("scan", "select", "fetch", "all", "extend"), default="all")
    parser.add_argument("--target", type=int, default=10_000)
    parser.add_argument("--groups", type=int, default=200)
    args = parser.parse_args()
    ledger = Ledger(LEDGER, BUDGET)
    if args.stage == "extend":
        select_extra(1_100, 50)  # About 1,000 after quality and near-duplicate checks.
        fetch(ledger, EXTRA)
        return
    if args.stage in ("scan", "all"):
        scan(ledger)
    if args.stage in ("select", "all"):
        select(args.target, args.groups)
    if args.stage in ("fetch", "all"):
        fetch(ledger)


if __name__ == "__main__":
    main()
