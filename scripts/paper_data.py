"""Shared read-only access to the published result tables. No model is loaded and no score is computed."""
import csv
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT, RESULTS = ROOT / "paper", ROOT / "results" / "tables"
MODELS = ("SVM-7", "CNN", "M5", "M6")


@lru_cache(None)
def table(name):
    with open(RESULTS / name, encoding="utf-8-sig", newline="") as handle:
        return tuple(csv.DictReader(handle))


def rows(name, **wanted):
    found = [r for r in table(name) if all(r[k] == str(v) for k, v in wanted.items())]
    if not found:
        raise LookupError((name, wanted))
    return found


def one(name, **wanted):
    found = rows(name, **wanted)
    if len(found) != 1:
        raise LookupError((name, wanted, len(found)))
    return found[0]


def result(model, arm, subset="common", trained="E05", dataset="A", seed=42):
    """One final-test cell at the frozen validation threshold."""
    return one("final_results.csv", trained=trained, model=model, dataset=dataset, seed=seed,
               arm=arm, subset=subset, threshold_policy="frozen")


def m6_m5(arm, dataset="A", seed=42):
    return one("final_comparisons.csv", comparison="M6 against M5", trained="E05", dataset=dataset,
               seed=seed, arm=arm, subset="common")
