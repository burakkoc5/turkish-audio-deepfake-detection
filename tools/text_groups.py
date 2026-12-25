"""Text groups that keep equal and near-equal sentences together.

Every normalised text of Common Voice and Alania gets a `text_group`. Texts whose
character-trigram Jaccard similarity reaches the threshold are linked, and links are
closed transitively. A later split must place a whole group, with all its real and
synthetic clips, in one part. This tool does not create a split.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from data_common import read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
THRESHOLD = 0.7
MIN_CHARS = 15  # Shorter texts (for example "evet") are grouped only when identical.


def shingles(text):
    padded = f" {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def similar_pairs(texts, threshold=THRESHOLD):
    """Exact set-similarity join with prefix filtering. Yields (i, j, similarity)."""
    sets = [shingles(t) for t in texts]
    frequency = Counter(s for group in sets for s in group)
    ordered = [sorted(group, key=lambda s: (frequency[s], s)) for group in sets]
    index = defaultdict(list)
    for i in sorted(range(len(texts)), key=lambda i: len(sets[i])):
        size = len(sets[i])
        prefix = ordered[i][:size - math.ceil(threshold * size) + 1]
        seen = set()
        for shingle in prefix:
            for j in index[shingle]:
                if j not in seen:
                    seen.add(j)
                    if len(sets[j]) >= threshold * size:
                        common = len(sets[i] & sets[j])
                        similarity = common / (size + len(sets[j]) - common)
                        if similarity >= threshold:
                            yield i, j, similarity
        for shingle in prefix:
            index[shingle].append(i)


def group_texts(texts, threshold=THRESHOLD):
    """Return ({text: group ID}, linked pairs). IDs do not depend on the input order."""
    texts = sorted(set(texts))
    long = [t for t in texts if len(t) >= MIN_CHARS]
    parent = {t: t for t in texts}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    pairs = [(long[i], long[j], s) for i, j, s in similar_pairs(long, threshold)]
    for a, b, _ in pairs:
        a, b = sorted((root(a), root(b)))
        parent[b] = a
    return {t: "grp_" + hashlib.sha256(root(t).encode("utf-8")).hexdigest()[:16] for t in texts}, pairs


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    real = Counter(r["normalized_text"] for r in read_csv(MANIFESTS / "common_voice_candidates.csv"))
    fake = Counter(r["normalized_text"] for name in ("alania_candidates.csv", "alania_candidates_extra.csv")
                   if (MANIFESTS / name).exists() for r in read_csv(MANIFESTS / name))
    groups, pairs = group_texts([*real, *fake])
    write_csv(MANIFESTS / "text_groups.csv", [
        {"normalized_text": t, "text_group": groups[t], "common_voice_clips": real[t],
         "alania_clips": fake[t]} for t in sorted(groups)])
    sizes = Counter(groups.values())
    source = lambda t: "both" if t in real and t in fake else "cv" if t in real else "alania"
    summary = {
        "threshold": THRESHOLD, "min_chars": MIN_CHARS, "texts": len(groups), "groups": len(sizes),
        "groups_with_several_texts": sum(s > 1 for s in sizes.values()),
        "texts_in_such_groups": sum(s for s in sizes.values() if s > 1),
        "largest_groups": sorted(sizes.values(), reverse=True)[:5],
        "pairs": len(pairs),
        "pairs_by_source": Counter("-".join(sorted((source(a), source(b)))) for a, b, _ in pairs),
        "exact_texts_in_both_sources": len(set(real) & set(fake))}
    write_csv(MANIFESTS / "text_group_pairs.csv",
              [{"text_a": a, "text_b": b, "similarity": round(s, 4)} for a, b, s in pairs])
    (MANIFESTS / "text_groups_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    ranked = sorted(pairs, key=lambda p: p[2])
    for a, b, s in ranked[:6] + ranked[len(ranked) // 2:len(ranked) // 2 + 4]:
        print(round(s, 2), "|", a, "|", b)
    biggest = sizes.most_common(1)[0][0]
    print("largest:", [t for t in sorted(groups) if groups[t] == biggest][:6])


if __name__ == "__main__":
    main()
