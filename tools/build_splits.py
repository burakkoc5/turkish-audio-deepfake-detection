"""Joint, matched and leakage-free splits for Datasets A and B.

Dataset A: Common Voice + Alania + MMS-TTS. Dataset B: the same real clips and the same
Alania clips, with every MMS clip replaced by an Alania clip from the same matching cell.
Both come from one selection:

    core pair      real + Alania                    in A and B
    swap triplet   real + MMS + Alania replacement  real in both, MMS in A, replacement in B

Speakers, voices and text groups are assigned to one part before any clip is chosen.
Matching uses trimmed duration (1 s) and normalised text length (10 characters), then the
nearest real clip inside the cell. The small parts choose first.

    build       write the manifests under data/manifests and the summary tables
    capacity    repeat the capacity simulation with the downloaded clips
    listening   write the listening forms (rating columns stay empty)

No audio is changed. Sealed manifests are never replaced.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

import analyze_datasets as base
from data_common import read_csv, write_csv
import matching_simulation as sim

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS, REPORTS = base.MANIFESTS, base.REPORTS
SEAL = REPORTS / "split_seal.json"
SEED = 42
CAP = 20
PARTS = ("test", "validation", "train")
SHARES = {"train": 0.78, "validation": 0.11, "test": 0.11}
TARGETS = {"train": (3000, 1000), "validation": (400, 100), "test": (400, 100)}  # Alania, MMS
SECONDS, TENS = range(1, 7), range(2, 11)  # 1-7 s and 20-109 characters.
REFERENCE_SECONDS = (7, 30)  # Longer than any matched clip, so never part of a split.
PROFILES = {32000: "32kHz_48kbps", 48000: "48kHz_64kbps", 44100: "44.1kHz_rare"}
METRICS = ("trimmed_duration", "duration", "text_chars", "chars_per_active_s_40db", "rms_dbfs",
           "edge_silence_s_40db", "bandwidth_hz")


# ---------------------------------------------------------------- candidate pool

def load_sources():
    """All candidates with measurements, text group and exclusion reason."""
    from analyze_three_sources import load_mms
    real, alania = base.load()
    extra = read_csv(MANIFESTS / "alania_candidates_extra.csv")
    for row in extra:
        row["audio"], row["speaker"] = str(base.ALANIA / row["file"]), row["voice_id"]
        row["duration"] = float(row["duration"])
        row["text_chars"] = len(row["normalized_text"])
        row["text_words"] = len(row["normalized_text"].split())
        row["chars_per_s"] = row["text_chars"] / row["duration"]
    mms = load_mms()
    base.add_measurements(real, MANIFESTS / "common_voice_audio.csv")
    base.add_measurements(alania, MANIFESTS / "alania_audio.csv")
    base.add_measurements(extra, MANIFESTS / "alania_audio_extra.csv")
    base.add_measurements(mms, MANIFESTS / "mms_audio.csv")
    groups = {r["normalized_text"]: r["text_group"] for r in read_csv(MANIFESTS / "text_groups.csv")}
    sources = {"common_voice": real, "alania": alania + extra, "mms": mms}
    for source, rows in sources.items():
        for row in rows:
            row["source"], row["text_group"] = source, groups[row["normalized_text"]]
    mms_groups = {r["text_group"] for r in mms}
    old_groups = {r["text_group"] for r in alania}
    for source, rows in sources.items():
        for row in rows:
            row["exclusion_reason"] = exclusion(row, mms_groups, old_groups)
    return sources


def exclusion(row, mms_groups, old_groups):
    if not row["readable"]:
        return "unreadable"
    reasons = []
    if row["source"] == "common_voice" and row["sample_rate_hz"] == 44100:
        reasons.append("sample_rate_44100_hz_D25")
    if row["trimmed_duration"] < base.MIN_TRIMMED:
        reasons.append("trimmed_duration_below_1_s")
    if row["rms_dbfs"] < base.MIN_RMS_DBFS:
        reasons.append("rms_below_-50_dbfs")
    if row["source"] == "mms" and not row["qc_pass"]:
        reasons.append("mms_quality_control")
    if row.get("component") == "extension":
        if row["text_group"] in mms_groups:
            reasons.append("text_group_shared_with_mms")
        if row["text_group"] in old_groups:
            reasons.append("text_group_shared_with_first_alania_pool")
    return ";".join(reasons)


def cell(row):
    return int(row["trimmed_duration"]), row["text_chars"] // 10


def in_region(row):
    seconds, tens = cell(row)
    return seconds in SECONDS and tens in TENS


# ---------------------------------------------------------------- zones

def assign(sizes, allowed, rng):
    """Give each speaker one part; the part with the lowest filled share takes the next one."""
    order = sorted(sizes)
    rng.shuffle(order)
    order.sort(key=lambda s: -sizes[s])
    load, home = Counter(), {}
    for speaker in order:
        part = min(allowed(speaker), key=lambda p: (load[p] / SHARES[p], p))
        home[speaker] = part
        load[part] += max(sizes[speaker], 1e-6)
    return home


def hash_zone(key):
    """Stable part for items that the selection leaves unassigned."""
    value = int(hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()[:12], 16) / 16 ** 12
    return "train" if value < 0.8 else "validation" if value < 0.9 else "test"


# ---------------------------------------------------------------- matching

def allocate(capacity, total):
    """Integers close to proportional, never above capacity. Sums to min(total, capacity)."""
    total = min(total, sum(capacity.values()))
    if not total:
        return {k: 0 for k in capacity}
    exact = {k: total * n / sum(capacity.values()) for k, n in capacity.items()}
    result = {k: int(x) for k, x in exact.items()}
    order = sorted(capacity, key=lambda k: (result[k] - exact[k], k))
    while sum(result.values()) < total:
        for key in order:
            if result[key] < capacity[key] and sum(result.values()) < total:
                result[key] += 1
    return result


def nearest(targets, pool):
    """Greedy nearest neighbours without replacement; returns one pool row per target."""
    pool, found = list(pool), []
    for target in targets:
        index = min(range(len(pool)), key=lambda i: (
            abs(pool[i]["trimmed_duration"] - target["trimmed_duration"])
            + abs(pool[i]["text_chars"] - target["text_chars"]) / 10, pool[i]["id"]))
        found.append(pool.pop(index))
    return found


def choose_part(part, real, alania, mms, targets, rng):
    """Matched selection for one part. Inputs hold only clips that this part may use."""
    n_alania, n_mms = targets
    tables = []
    for rows in (real, alania, mms):  # One clip per text group and source.
        table, seen = defaultdict(list), set()
        for row in rng.sample(sorted(rows, key=lambda r: r["id"]), len(rows)):
            if in_region(row) and row["text_group"] not in seen:
                seen.add(row["text_group"])
                table[cell(row)].append(row)
        tables.append(table)
    real_cells, alania_cells, mms_cells = tables
    counts = allocate({c: min(len(real_cells[c]), len(rows)) for c, rows in sorted(alania_cells.items())},
                      n_alania + n_mms)
    swaps = allocate({c: min(n, len(mms_cells[c])) for c, n in counts.items()}, n_mms)
    chosen = []

    def add(row, role, pair):
        chosen.append({**row, "split": part, "role": role, "pair_id": pair})

    for key in sorted(counts):
        synthetic = rng.sample(mms_cells[key], swaps[key])
        replacements = nearest(synthetic, alania_cells[key])
        used = {r["id"] for r in replacements}
        rest = [r for r in alania_cells[key] if r["id"] not in used]
        core = rng.sample(rest, counts[key] - swaps[key])
        partners = nearest(synthetic + core, real_cells[key])
        for number, partner in enumerate(partners):
            pair = f"{part}_{key[0]}s_{key[1] * 10:03d}c_{number:04d}"
            if number < len(synthetic):
                add(partner, "real_swap", pair)
                add(synthetic[number], "mms", pair)
                add(replacements[number], "alania_replacement", pair)
            else:
                add(partner, "real_core", pair)
                add(core[number - len(synthetic)], "alania_core", pair)
    return chosen


def plan_references(chosen, alania, owner):
    """XTTS-v2 plan: speak each core test text with another clip of the same Alania voice."""
    by_voice = defaultdict(list)
    for row in alania:
        if (REFERENCE_SECONDS[0] <= row["trimmed_duration"] and row["duration"] <= REFERENCE_SECONDS[1]
                and not row["exclusion_reason"] and owner.get(row["text_group"], "test") == "test"):
            by_voice[row["speaker"]].append(row)
    plan = []
    for row in chosen:
        options = [r for r in by_voice[row["speaker"]] if r["text_group"] != row["text_group"]]
        if row["role"] == "alania_core" and options:
            reference = min(options, key=lambda r: (r["duration"], r["id"]))
            plan.append({"planned_sample_id": "xtts_" + row["id"], "pair_id": row["pair_id"],
                         "test_text": row["text_spoken"], "text_group": row["text_group"],
                         "paired_alania_id": row["id"], "voice_id": row["speaker"],
                         "reference_id": reference["id"], "reference_file": reference["file"],
                         "reference_duration": reference["duration"],
                         "reference_text_group": reference["text_group"], "status": "planned"})
    return plan


def make_splits(sources, targets=TARGETS):
    """Return (chosen rows, XTTS plan, speaker zones, text owners). Deterministic."""
    rng = random.Random(SEED)
    good = {s: [r for r in sorted(rows, key=lambda r: r["id"]) if not r["exclusion_reason"]]
            for s, rows in sources.items()}
    real = sim.capped([r for r in good["common_voice"] if in_region(r)], CAP, rng)
    zones = {}
    for source, rows in (("common_voice", real), ("alania", [r for r in good["alania"] if in_region(r)])):
        sizes = Counter({r["speaker"]: 0 for r in sources[source]})
        sizes.update(r["speaker"] for r in rows)
        if source == "alania":
            long = {r["speaker"] for r in good["alania"] if r["trimmed_duration"] >= REFERENCE_SECONDS[0]
                    and r["duration"] <= REFERENCE_SECONDS[1]}
            allowed = lambda v: PARTS if v in long else ("validation", "train")
        else:
            allowed = lambda v: PARTS
        zones[source] = assign({s: n for s, n in sizes.items() if n}, allowed, rng)
        for speaker in sorted(sizes):
            zones[source].setdefault(speaker, hash_zone(speaker))
    owner, chosen, plan = {}, [], []
    for part in PARTS:
        free = lambda r: owner.get(r["text_group"], part) == part
        rows = choose_part(part, [r for r in real if zones["common_voice"][r["speaker"]] == part and free(r)],
                           [r for r in good["alania"] if zones["alania"][r["speaker"]] == part and free(r)],
                           [r for r in good["mms"] if free(r)], targets[part], rng)
        chosen += rows
        owner.update({r["text_group"]: part for r in rows})
        if part == "test":
            plan = plan_references(rows, good["alania"], owner)
            owner.update({r["reference_text_group"]: part for r in plan})
    return chosen, plan, zones, owner


# ---------------------------------------------------------------- outputs

def in_a(row):
    return row["role"] != "alania_replacement"


def in_b(row):
    return row["role"] != "mms"


def manifest_rows(chosen):
    order = {p: i for i, p in enumerate(("train", "validation", "test"))}
    return [{
        "sample_id": r["id"], "source": r["source"], "label": "real" if r["source"] == "common_voice" else "synthetic",
        "split": r["split"], "in_dataset_a": in_a(r), "in_dataset_b": in_b(r), "role": r["role"],
        "common_evaluation": r["split"] != "train" and r["role"] in ("real_core", "alania_core"),
        "pair_id": r["pair_id"], "speaker": r["speaker"], "text_group": r["text_group"],
        "normalized_text": r["normalized_text"],
        "cell": f"{cell(r)[0]}s_{cell(r)[1] * 10:03d}c",
        "native_sample_rate_hz": int(r["sample_rate_hz"]),
        "codec_profile": PROFILES[int(r["sample_rate_hz"])] if r["source"] == "common_voice" else "",
        **{k: round(r[k], 4) for k in METRICS}, "file": Path(r["audio"]).relative_to(ROOT).as_posix()}
        for r in sorted(chosen, key=lambda r: (order[r["split"]], r["pair_id"], r["source"], r["id"]))]


def pool_rows(sources, chosen, zones, owner):
    """Every candidate with its zone, so that E08 can draw an unmatched sample safely."""
    selected = {(r["source"], r["id"]): r["split"] for r in chosen}
    table = []
    for source, rows in sources.items():
        for r in sorted(rows, key=lambda r: r["id"]):
            text_zone = owner.get(r["text_group"]) or hash_zone(r["text_group"])
            speaker_zone = zones[source][r["speaker"]] if source in zones else ""
            table.append({
                "sample_id": r["id"], "source": source, "component": r.get("component", ""),
                "speaker": r["speaker"], "text_group": r["text_group"],
                "source_text_id": r.get("source_text_id", ""), "linked_real_ids": r.get("linked_real_ids", ""),
                "speaker_zone": speaker_zone, "text_zone": text_zone,
                "e08_zone": text_zone if speaker_zone in ("", text_zone) and r["readable"] else "",
                "selected_split": selected.get((source, r["id"]), ""),
                "exclusion_reason": r["exclusion_reason"],
                "codec_profile": PROFILES.get(int(r["sample_rate_hz"]), "") if source == "common_voice" else "",
                **{k: round(r[k], 4) if r.get(k) is not None else "" for k in METRICS}})
    return table


def views(chosen):
    """Named subsets used in the reports: (dataset, split, rows)."""
    for part in ("train", "validation", "test"):
        rows = [r for r in chosen if r["split"] == part]
        yield "A", part, [r for r in rows if in_a(r)]
        yield "B", part, [r for r in rows if in_b(r)]
        if part != "train":
            yield "common", part, [r for r in rows if r["role"] in ("real_core", "alania_core")]
            yield "MMS only", part, [r for r in rows if r["role"] in ("real_swap", "mms")]


def summary_table(chosen):
    table = []
    for name, part, rows in views(chosen):
        for source in ("common_voice", "alania", "mms"):
            some = [r for r in rows if r["source"] == source]
            if not some:
                continue
            speakers = Counter(r["speaker"] for r in some)
            codecs = Counter(PROFILES[int(r["sample_rate_hz"])] for r in some) if source == "common_voice" else {}
            table.append({
                "dataset": name, "split": part, "source": source, "clips": len(some),
                "hours": round(sum(r["duration"] for r in some) / 3600, 3),
                "speakers": len(speakers), "max_clips_per_speaker": max(speakers.values()),
                "median_clips_per_speaker": statistics.median(speakers.values()),
                "share_of_top_10_speakers": round(sum(n for _, n in speakers.most_common(10)) / len(some), 4),
                "text_groups": len({r["text_group"] for r in some}),
                "codec_32kHz_48kbps": codecs.get("32kHz_48kbps", ""),
                "codec_48kHz_64kbps": codecs.get("48kHz_64kbps", "")})
    return table


def balance_table(chosen):
    table = []
    for name, part, rows in views(chosen):
        real = [r for r in rows if r["source"] == "common_voice"]
        fakes = [r for r in rows if r["source"] != "common_voice"]
        groups = {"real vs all synthetic": (real, fakes)}
        if name == "A":
            groups["real_core vs alania"] = ([r for r in real if r["role"] == "real_core"],
                                             [r for r in fakes if r["source"] == "alania"])
            groups["real_swap vs mms"] = ([r for r in real if r["role"] == "real_swap"],
                                          [r for r in fakes if r["source"] == "mms"])
        if name == "B":
            swapped = [r for r in fakes if r["role"] == "alania_replacement"]
            groups["mms (A) vs its alania replacement (B)"] = (
                [r for r in chosen if r["split"] == part and r["role"] == "mms"], swapped)
        for label, (left, right) in groups.items():
            for metric in METRICS:
                a, b = base.values(left, metric), base.values(right, metric)
                if len(a) > 1 and len(b) > 1:
                    ks, smd = base.distance(a, b)
                    table.append({"dataset": name, "split": part, "comparison": label, "metric": metric,
                                  "n_left": len(a), "n_right": len(b), "mean_left": round(float(a.mean()), 4),
                                  "mean_right": round(float(b.mean()), 4), "smd": smd, "ks": ks,
                                  "smd_target_met": abs(smd) < 0.10 if metric in ("trimmed_duration", "text_chars")
                                  and smd is not None else ""})
    return table


def build(output=MANIFESTS, reports=REPORTS):
    if SEAL.exists() and output == MANIFESTS:
        raise SystemExit("The splits are sealed. Nothing was changed.")
    sources = load_sources()
    chosen, plan, zones, owner = make_splits(sources)
    rows = manifest_rows(chosen)
    write_csv(output / "split_master.csv", rows)
    write_csv(output / "split_dataset_a.csv", [r for r in rows if r["in_dataset_a"]])
    write_csv(output / "split_dataset_b.csv", [r for r in rows if r["in_dataset_b"]])
    write_csv(output / "split_common_evaluation.csv", [r for r in rows if r["common_evaluation"]])
    write_csv(output / "xtts_test_plan.csv", plan)
    write_csv(output / "candidate_pool.csv", pool_rows(sources, chosen, zones, owner))
    write_csv(reports / "split_summary.csv", summary_table(chosen))
    write_csv(reports / "split_balance.csv", balance_table(chosen))
    print("selected", dict(Counter((r["split"], r["role"]) for r in chosen)))
    print("xtts plan", len(plan), "texts,", len({r["voice_id"] for r in plan}), "voices")
    for source, items in sources.items():
        print(source, "excluded", dict(Counter(r["exclusion_reason"] for r in items if r["exclusion_reason"])))
    for r in balance_table(chosen):
        if r["comparison"] == "real vs all synthetic" or "vs its" in r["comparison"]:
            print(r["dataset"], r["split"], r["comparison"], r["metric"], r["smd"], r["ks"])


def capacity(trials=10):
    sources = load_sources()
    good = {s: [r for r in rows if not r["exclusion_reason"]] for s, rows in sources.items()}
    table = []
    for name, sizes in (("A planned mix", TARGETS),
                        ("B without MMS, same total size", {p: (a + m, 0) for p, (a, m) in TARGETS.items()})):
        fakes = {"alania": good["alania"], **({"mms": good["mms"]} if sizes["train"][1] else {})}
        goals = {p: {"alania": a, **({"mms": m} if m else {})} for p, (a, m) in sizes.items()}
        results = []
        for number in range(trials):
            result = sim.trial(good["common_voice"], fakes, goals, SEED + number)
            sim.check(result)
            results.append(result)
        reached = sum(all(len(r[p][s]) == n for p in goals for s, n in goals[p].items()) for r in results)
        for part in ("train", "validation", "test"):
            for source in ("real", *fakes):
                found = [len(r[part][source]) for r in results]
                goal = sum(goals[part].values()) if source == "real" else goals[part][source]
                table.append({"scenario": name, "part": part, "source": source, "target": goal,
                              "found_min": min(found), "found_median": statistics.median(found),
                              "found_max": max(found), "trials": trials, "trials_reaching_all_targets": reached})
    write_csv(REPORTS / "matching_capacity_v3.csv", table)
    for row in table:
        print(*row.values(), sep=" | ")


def listening():
    """Forms for human listening. Existing forms are kept, because they may hold ratings."""
    import generate_mms as mms
    affected = {name: set(json.loads((ROOT / f"artifacts/reference/mms/affected_{name}.json").read_text()))
                for name in ("pilot", "candidates")}
    good = sorted((r for r in read_csv(mms.MANIFEST) if r["quality_control_status"] == "pass"),
                  key=lambda r: r["sample_id"])
    forms = {
        "listening_qc.csv": [(f"data/pilot/mms/mms_pilot_{i:02d}.wav", t, f"mms_pilot_{i:02d}" in affected["pilot"])
                             for i, t in enumerate(mms.PILOT_TEXTS)],
        "listening_qc_candidates.csv": [
            (f"data/raw/mms/{r['file']}", r["text"], r["sample_id"] in affected["candidates"])
            for r in random.Random(SEED).sample(good, 20)]}
    for name, items in forms.items():
        path = REPORTS / name
        if path.exists():
            print("kept", name)
            continue
        with path.open("w", encoding="utf-8-sig", newline="") as handle:  # BOM: Excel shows Turkish letters.
            writer = csv.writer(handle)
            writer.writerow(["file_name", "expected_text", "tokenizer_affected", "pronunciation_correct",
                             "intelligibility_1_to_5", "missing_words", "audio_artifacts", "notes"])
            writer.writerows([file, text, flag, "", "", "", "", ""] for file, text, flag in items)
        print("wrote", name, len(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("build", "capacity", "listening"))
    parser.add_argument("--output", type=Path, help="write a repeat build to this folder")
    args = parser.parse_args()
    if args.stage == "build":
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            build(args.output, args.output)
        else:
            build()
    elif args.stage == "capacity":
        capacity()
    else:
        listening()


if __name__ == "__main__":
    main()
