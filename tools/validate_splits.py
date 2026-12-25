"""Independent checks of the split manifests.

Speakers, voices and texts are read again from the original source files, text groups are
recomputed with a different library, and the audio samples are hashed. Nothing from
build_splits.py is imported. `--seal` records SHA256 values of the manifests, and only
works when every check passes. `--verify-seal` compares the files with that record.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path

import networkx as nx
import pyarrow.parquet as pq
import soundfile as sf

from data_common import normalize_text, read_csv, write_csv
from text_groups import THRESHOLD, similar_pairs

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS, REPORTS = ROOT / "data" / "manifests", ROOT / "reports"
SEAL = REPORTS / "split_seal.json"
SEALED = ("split_master.csv", "split_dataset_a.csv", "split_dataset_b.csv", "split_common_evaluation.csv",
          "xtts_test_plan.csv", "candidate_pool.csv", "text_groups.csv")
CV = ROOT / "data/raw/common_voice/cv-corpus-28.0-2026-12-04/tr"
EXPECTED = {("A", "train"): (4000, 3000, 1000), ("A", "validation"): (500, 400, 100), ("A", "test"): (500, 400, 100),
            ("B", "train"): (4000, 4000, 0), ("B", "validation"): (500, 500, 0), ("B", "test"): (500, 500, 0)}
PARTS = ("train", "validation", "test")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio_hash(path):
    samples, rate = sf.read(path, dtype="float32")
    return hashlib.sha256(str(rate).encode() + samples.tobytes()).hexdigest()


def overlaps(rows, key):
    """Values of `key` that occur in more than one split, with the splits."""
    where = defaultdict(set)
    for row in rows:
        where[row[key]].add(row["split"])
    return {k: v for k, v in where.items() if len(v) > 1}


def pair_problems(rows):
    """Pairs that break the A/B design: same split and cell, one real clip, right roles."""
    pairs, bad = defaultdict(list), []
    for row in rows:
        pairs[row["pair_id"]].append(row)
    for name, members in pairs.items():
        roles = sorted(r["role"] for r in members)
        if (roles not in (["alania_core", "real_core"], ["alania_replacement", "mms", "real_swap"])
                or len({r["cell"] for r in members}) != 1 or len({r["split"] for r in members}) != 1):
            bad.append(name)
    return bad


def raw_identity(rows):
    """Attach client_id or voice_id and the text, both read from the original files."""
    by_path = {}
    with (CV / "validated.tsv").open(encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
            by_path[item["path"]] = (item["client_id"], item["sentence"])
    table = pq.read_table(MANIFESTS / "alania_context.parquet", columns=["id", "voice_id", "text_spoken"])
    voices = {r["id"]: (r["voice_id"], r["text_spoken"]) for r in table.to_pylist()}
    texts = {r["sample_id"]: r["text"] for r in read_csv(MANIFESTS / "mms_texts.csv")}
    for row in rows:
        if row["source"] == "common_voice":
            row["raw_speaker"], text = by_path[Path(row["file"]).name]
        elif row["source"] == "alania":
            row["raw_speaker"], text = voices[row["sample_id"]]
        else:
            row["raw_speaker"], text = "mms_single_voice", texts[row["sample_id"]]
        row["raw_text"] = normalize_text(text)


def group_check():
    """Rebuild the connected components with networkx and describe their sizes."""
    rows = read_csv(MANIFESTS / "text_groups.csv")
    graph = nx.Graph()
    graph.add_nodes_from(r["normalized_text"] for r in rows)
    graph.add_edges_from((p["text_a"], p["text_b"]) for p in read_csv(MANIFESTS / "text_group_pairs.csv"))
    ours = defaultdict(set)
    for r in rows:
        ours[r["text_group"]].add(r["normalized_text"])
    parts = [frozenset(c) for c in nx.connected_components(graph)]
    equal = set(parts) == {frozenset(v) for v in ours.values()}
    clips = {r["normalized_text"]: (int(r["common_voice_clips"]), int(r["alania_clips"])) for r in rows}
    sizes = Counter(map(len, parts))
    table = [{"section": "size_distribution", "texts_in_group": n, "groups": c, "texts": n * c,
              "common_voice_clips": sum(clips[t][0] for p in parts if len(p) == n for t in p),
              "alania_clips": sum(clips[t][1] for p in parts if len(p) == n for t in p)} for n, c in sorted(sizes.items())]
    from text_groups import shingles
    for part in sorted(parts, key=lambda p: (-len(p), min(p)))[:10]:
        sets = [shingles(t) for t in sorted(part)]
        values = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        table.append({"section": "largest_groups", "texts_in_group": len(part), "groups": 1, "texts": len(part),
                      "common_voice_clips": sum(clips[t][0] for t in part), "alania_clips": sum(clips[t][1] for t in part),
                      "direct_links_share": round(sum(v >= THRESHOLD for v in values) / len(values), 4),
                      "lowest_similarity": round(min(values), 4),
                      "longest_chain": nx.diameter(graph.subgraph(part)), "example": min(part)})
    write_csv(REPORTS / "text_group_sizes.csv", table)
    return equal


def run_checks():
    rows = read_csv(MANIFESTS / "split_master.csv")
    a, b = read_csv(MANIFESTS / "split_dataset_a.csv"), read_csv(MANIFESTS / "split_dataset_b.csv")
    plan, pool = read_csv(MANIFESTS / "xtts_test_plan.csv"), read_csv(MANIFESTS / "candidate_pool.csv")
    raw_identity(rows)
    checks = []

    def check(name, scope, violations, note="", expected=0):
        checks.append({"check": name, "scope": scope, "violations": violations, "expected": expected,
                       "result": "pass" if violations == expected else "fail", "note": note})

    named = {"A": a, "B": b}
    for (name, part), goal in EXPECTED.items():
        found = Counter(r["source"] for r in named[name] if r["split"] == part)
        got = tuple(found[s] for s in ("common_voice", "alania", "mms"))
        check(f"class counts {part}", name, sum(abs(x - y) for x, y in zip(got, goal)), f"CV/Alania/MMS = {got}")
    ids = lambda items, source=None: {(r["sample_id"], r["split"]) for r in items if source in (None, r["source"])}
    check("master equals union of A and B", "A+B", len(ids(rows) ^ (ids(a) | ids(b))))
    check("duplicate sample IDs", "A+B", len(rows) - len({(r["source"], r["sample_id"]) for r in rows}))
    check("Common Voice clips or splits differ between A and B", "A vs B", len(ids(a, "common_voice") ^ ids(b, "common_voice")))
    check("Alania clips of A missing from the same split of B", "A vs B", len(ids(a, "alania") - ids(b, "alania")))
    check("MMS clips in B", "B", len(ids(b, "mms")))
    check("pairs that break the pairing rules", "A+B", len(pair_problems(rows)))
    for source, label in (("common_voice", "client_id"), ("alania", "voice_id")):
        some = [r for r in rows if r["source"] == source]
        check(f"{label} in several splits (original metadata)", "A+B", len(overlaps(some, "raw_speaker")),
              f"{len({r['raw_speaker'] for r in some})} identities")
        check(f"{label} missing", "A+B", sum(not r["raw_speaker"] for r in some))
    check("MMS voice in several splits", "A", len(overlaps([r for r in rows if r["source"] == "mms"], "raw_speaker")),
          "Documented exception: the model has one voice", expected=1)
    most = Counter(r["raw_speaker"] for r in rows if r["source"] == "common_voice").most_common(1)[0][1]
    check("Common Voice speakers above 20 clips", "A+B", sum(n > 20 for n in Counter(
        r["raw_speaker"] for r in rows if r["source"] == "common_voice").values()), f"maximum {most}")
    check("text_group in several splits", "A+B", len(overlaps(rows, "text_group")))
    check("exact text in several splits (original text)", "A+B", len(overlaps(rows, "raw_text")))
    check("manifest text differs from original text", "A+B", sum(r["raw_text"] != r["normalized_text"] for r in rows))
    where = {}
    for r in rows:
        where[r["raw_text"]] = r["split"]
    texts = sorted(where)
    check(f"similar texts (Jaccard >= {THRESHOLD}) in different splits, recomputed", "A+B",
          sum(where[texts[i]] != where[texts[j]] for i, j, _ in similar_pairs([t for t in texts])))
    with ProcessPoolExecutor(6) as workers:
        hashes = workers.map(audio_hash, [str(ROOT / r["file"]) for r in rows], chunksize=100)
        for row, value in zip(rows, hashes):
            row["audio_hash"] = value
    check("identical audio in several splits", "A+B", len(overlaps(rows, "audio_hash")), f"{len(rows)} clips decoded")
    check("identical audio inside one split", "A+B", len(rows) - len({r["audio_hash"] for r in rows}))
    reasons = {(r["source"], r["sample_id"]): r for r in pool}
    check("selected clips with an exclusion reason", "A+B", sum(bool(reasons[r["source"], r["sample_id"]]["exclusion_reason"]) for r in rows))
    check("44.1 kHz Common Voice clips without the D25 reason", "pool", sum(
        r["codec_profile"] == "44.1kHz_rare" and "D25" not in r["exclusion_reason"] for r in pool),
        f"{sum('D25' in r['exclusion_reason'] for r in pool)} clips excluded")
    check("44.1 kHz clips selected", "A+B", sum(r["native_sample_rate_hz"] == "44100" for r in rows))
    zone_errors = sum(r["e08_zone"] != r["selected_split"] for r in pool if r["selected_split"])
    check("selected clips outside their own zone", "pool", zone_errors)
    used = [r for r in pool if r["e08_zone"]]
    for key, some in (("speaker", [r for r in used if r["source"] != "mms"]), ("text_group", used)):
        check(f"{key} in several E08 zones", "pool", len(overlaps([{**r, "split": r["e08_zone"]} for r in some], key)))
    linked = {i for r in pool if r["source"] == "mms" for i in r["linked_real_ids"].split(";")}
    known = {r["sample_id"] for r in pool if r["source"] == "common_voice"}
    zone = {r["sample_id"]: r["text_zone"] for r in pool if r["source"] == "common_voice"}
    check("MMS linked_real_ids that are unknown or in another text zone", "pool", len(linked - known) + sum(
        zone.get(i) != r["text_zone"] for r in pool if r["source"] == "mms" for i in r["linked_real_ids"].split(";")),
        f"{len(linked)} links")
    not_test = [r for r in rows if r["split"] != "test"]
    check("XTTS reference voices in train or validation", "XTTS plan",
          len({r["voice_id"] for r in plan} & {r["raw_speaker"] for r in not_test}), f"{len({r['voice_id'] for r in plan})} voices")
    check("XTTS test or reference text groups in train or validation", "XTTS plan", len(
        {r[k] for r in plan for k in ("text_group", "reference_text_group")} & {r["text_group"] for r in not_test}))
    check("XTTS references used as split clips", "XTTS plan", len({r["reference_id"] for r in plan} & {r["sample_id"] for r in rows}))
    context = {r["id"]: r for r in pq.read_table(
        MANIFESTS / "alania_context.parquet", columns=["id", "voice_id", "text_spoken"]).to_pylist()}
    pairs = [(context[r["paired_alania_id"]], context[r["reference_id"]]) for r in plan]
    check("XTTS reference is the target clip", "XTTS plan", sum(t["id"] == r["id"] for t, r in pairs), f"{len(pairs)} planned clips")
    check("XTTS reference has the target text", "XTTS plan", sum(
        normalize_text(t["text_spoken"]) == normalize_text(r["text_spoken"]) for t, r in pairs))
    check("XTTS reference has another voice_id (original metadata)", "XTTS plan", sum(t["voice_id"] != r["voice_id"] for t, r in pairs))
    check("text groups differ from networkx components", "text groups", int(not group_check()))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--verify-seal", action="store_true")
    args = parser.parse_args()
    if args.verify_seal:
        saved = json.loads(SEAL.read_text(encoding="utf-8"))
        changed = [n for n, h in saved["sha256"].items() if sha256(MANIFESTS / n) != h]
        print("seal is intact" if not changed else f"CHANGED: {changed}")
        raise SystemExit(bool(changed))
    checks = run_checks()
    write_csv(REPORTS / "leakage_checks.csv", checks)
    for c in checks:
        print(c["result"].upper(), "|", c["check"], "|", c["scope"], "|", c["violations"], "|", c["note"])
    failed = sum(c["result"] == "fail" for c in checks)
    print(f"{len(checks) - failed}/{len(checks)} checks passed")
    if args.seal and not failed:
        if SEAL.exists():
            raise SystemExit("A seal already exists; refusing to replace it.")
        SEAL.write_text(json.dumps({"status": "final", "phase": "2A", "seed": 42, "checks_passed": len(checks),
                                    "sha256": {n: sha256(MANIFESTS / n) for n in SEALED}}, indent=2) + "\n", encoding="utf-8")
        print("sealed")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
