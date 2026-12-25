"""Training inventory from the plan, the registry and the attempt log.

    write                 reports/phase6c_inventory.csv
    complete EXPERIMENT   exit code 0 only if every planned model is registered with an unchanged file
"""
import argparse
from collections import Counter
import re
import sys

from data_common import read_csv, write_csv
from svm_data import REPORTS, ROOT, file_hash
from train_arms import EXPERIMENTS, MODELS, REGISTRY, planned

LOG, OUT = ROOT / "artifacts" / "logs" / "phase6c" / "attempts.tsv", REPORTS / "phase6c_inventory.csv"


def family(model):
    return "SVM" if model.startswith("SVM") else "CNN" if model == "CNN" else "MLP"


def attempts():
    """Attempts per job. A start line without an end line is the running or an interrupted attempt."""
    found = {}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            name, start, end, code, reason = (line.split("\t") + [""] * 5)[:5]
            found.setdefault(name, {})[start] = (end, code, reason)
    return found


def clean(reason):
    """No local paths in a report."""
    return re.sub(r"[A-Za-z]:[\\/][^\s'\"]*[\\/]", "", reason)[:200]


def inventory():
    known = {r["model_id"]: r for r in read_csv(REGISTRY)} if REGISTRY.exists() else {}
    log = attempts()
    newest = max((s for a in log.values() for s in a), default="")
    rows = []
    for experiment in EXPERIMENTS:
        for model_id in planned(experiment):
            _, model, dataset, seed = model_id.split("_")
            mine = log.get(model_id if model == "CNN" else f"{experiment}_fast", {})
            path = MODELS / f"{model_id}{'.joblib' if family(model) == 'SVM' else '.pt'}"
            r, last = known.get(model_id), max(mine, default=None)
            end, code, reason = mine[last] if last else ("", "", "")
            if r:
                status = "completed" if path.exists() and file_hash(path) == r["file_sha256"] else "failed"
                earlier = [clean(why) or f"exit code {c}" for _, c, why in mine.values() if c not in ("", "0")]
                reason = "; ".join(f"earlier attempt: {e}" for e in earlier) if status == "completed" else "model file missing or changed"
            elif not last:
                status, reason = "pending", ""
            elif not end:
                status, reason = ("running", "") if last == newest else ("interrupted", "no end record")
            else:
                status, reason = "failed", clean(reason) or f"exit code {code}, model not registered"
            r = r or {}
            rows.append({"model_id": model_id, "experiment": experiment, "family": family(model), "model": model, "dataset": dataset, "seed": int(seed[4:]), "condition": "+".join(EXPERIMENTS[experiment]["train"]),
                         "status": status, "train_seconds": round(float(r["train_seconds"]), 2) if r else "", "checkpoint": path.relative_to(ROOT).as_posix() if r else "",
                         "checkpoint_epoch": r.get("checkpoint_epoch", ""), "epochs_run": r.get("epochs_run", ""), "optimizer_steps": r.get("optimizer_steps", ""), "attempts": len(mine), "earlier_failed_attempts": sum(c not in ("", "0") for _, c, _ in mine.values()), "failure_reason": reason})
    return rows


def write():
    rows = inventory()
    write_csv(OUT, rows)
    print(len(rows), "planned models:", dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("write", "complete"))
    parser.add_argument("experiment", nargs="?", choices=tuple(EXPERIMENTS))
    args = parser.parse_args()
    if args.stage == "write":
        write()
    else:
        sys.exit(any(r["status"] != "completed" for r in inventory() if r["experiment"] == args.experiment))
