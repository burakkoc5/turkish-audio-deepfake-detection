"""Can the planned set sizes be reached under all separation rules?

In-memory simulation. No split is written. In every trial:
  - Common Voice speakers and Alania voices belong to one part only;
  - MMS has one voice, which appears in every part (documented exception);
  - a text group is used by one part only, across all three sources;
  - at most one clip per text group and class, and 20 clips per real speaker;
  - real and synthetic counts are equal in each 1 s x 10 character cell, using
    trimmed duration.
A maximum flow finds the largest possible count per part, so a shortfall is caused by
the pools drawn in that trial and not by the order in which cells are filled.
"""
from collections import Counter, defaultdict
import random

import networkx as nx

PARTS = ("test", "validation", "train")  # Small parts choose first.
SPEAKER_SHARES = {"train": 0.76, "validation": 0.12, "test": 0.12}
CAP = 20


def cell(row):
    return int(row["trimmed_duration"]), min(row["text_chars"] // 10, 15)


def capped(rows, cap, rng):
    counts, kept = Counter(), []
    for row in rng.sample(rows, len(rows)):
        if counts[row["speaker"]] < cap:
            counts[row["speaker"]] += 1
            kept.append(row)
    return kept


def assign_speakers(rows, shares, rng):
    sizes = Counter(r["speaker"] for r in rows)
    order = sorted(sizes)
    rng.shuffle(order)
    order.sort(key=lambda s: -sizes[s])
    load, home = Counter(), {}
    for speaker in order:
        part = max(shares, key=lambda p: shares[p] * len(rows) - load[p])
        home[speaker] = part
        load[part] += sizes[speaker]
    return home


def by_cell(rows, used_groups, rng):
    """Clips per cell, one per text group, without groups that other parts use."""
    table, seen = defaultdict(list), set()
    for row in rng.sample(rows, len(rows)):
        if row["text_group"] not in used_groups and row["text_group"] not in seen:
            seen.add(row["text_group"])
            table[cell(row)].append(row)
    return table


def best_counts(real, synthetic, targets):
    """Maximum matched counts: {source: {cell: count}}."""
    graph = nx.DiGraph()
    graph.add_node("start")
    graph.add_node("end")
    for source, table in synthetic.items():
        if targets.get(source):
            graph.add_edge("start", source, capacity=targets[source])
            for key, rows in table.items():
                if key in real:
                    graph.add_edge(source, key, capacity=len(rows))
    for key, rows in real.items():
        if graph.has_node(key):
            graph.add_edge(key, "end", capacity=len(rows))
    flow = nx.maximum_flow(graph, "start", "end")[1]
    return {s: {k: n for k, n in flow.get(s, {}).items() if n} for s in targets}


def trial(real, synthetic, targets, seed, cap=CAP):
    """Return {part: {"real": rows, source: rows, ...}} for one random trial."""
    rng = random.Random(seed)
    cells = {cell(r) for rows in synthetic.values() for r in rows}
    pool = capped([r for r in real if cell(r) in cells], cap, rng)
    home = assign_speakers(pool, SPEAKER_SHARES, rng)
    voices = {s: assign_speakers(rows, SPEAKER_SHARES, rng) if s != "mms" else None
              for s, rows in synthetic.items()}
    owner, result = {}, {}
    for part in PARTS:
        taken = {g for g, p in owner.items() if p != part}
        real_cells = by_cell([r for r in pool if home[r["speaker"]] == part], taken, rng)
        fake_cells, fake_groups = {}, set()
        for source, rows in synthetic.items():
            allowed = [r for r in rows if voices[source] is None or voices[source][r["speaker"]] == part]
            fake_cells[source] = by_cell(allowed, taken | fake_groups, rng)
            fake_groups |= {r["text_group"] for rs in fake_cells[source].values() for r in rs}
        counts = best_counts(real_cells, fake_cells, targets[part])
        chosen = {"real": []}
        need = Counter()
        for source, plan in counts.items():
            chosen[source] = [r for k, n in plan.items() for r in fake_cells[source][k][:n]]
            need.update(plan)
        for key, n in need.items():
            chosen["real"] += real_cells[key][:n]
        for rows in chosen.values():
            for row in rows:
                owner[row["text_group"]] = part
        result[part] = chosen
    return result


def check(result, cap=CAP):
    """Raise if any separation rule is broken."""
    for left in PARTS:
        real = result[left]["real"]
        assert len(real) == sum(len(v) for k, v in result[left].items() if k != "real")
        assert max(Counter(r["speaker"] for r in real).values(), default=0) <= cap
        need = Counter(cell(r) for k, v in result[left].items() if k != "real" for r in v)
        assert Counter(map(cell, real)) == need
        for right in PARTS:
            if left < right:
                for source in result[left]:
                    if source != "mms":
                        a, b = ({r["speaker"] for r in result[p][source]} for p in (left, right))
                        assert not a & b, f"{source} speaker overlap"
                a, b = ({r["text_group"] for rows in result[p].values() for r in rows}
                        for p in (left, right))
                assert not a & b, "text group overlap"
