"""The E01 diagnostic baseline for the final test.

    prepare   rebuild the logistic regressions of run_e01.py and store them, only if they reproduce its results

run_e01.py stored the results and weights of E01 but not the fitted objects. The fit has no random part and no
tuned setting, so the same training clips must give the same weights and validation results. If one
stored value differs, nothing is written. Final test clips are not touched here.
"""
import sys

import joblib
import numpy as np

import run_e01
from data_common import read_csv, write_csv
from final_arms import MANIFESTS, ROOT, load_arm
from validate_preprocessing import REPORTS, load_inspected

FOLDER = ROOT / "artifacts" / "models" / "e01"
WHEN = ("before", "after")


def prepare():
    rows, stored = run_e01.load(), {}
    results, weights, _ = run_e01.run(rows)
    text = lambda table: [{k: str(v) for k, v in r.items()} for r in table]  # noqa: E731
    same = text(results) == read_csv(REPORTS / "e01_results.csv") and text(weights) == read_csv(REPORTS / "e01_weights.csv")
    write_csv(REPORTS / "final_checks_e01.csv", [{"check": "E01 weights or validation results differ from run_e01.py", "violations": int(not same), "result": "pass" if same else "fail"}])
    if not same:
        raise SystemExit("E01 was not reproduced; nothing was stored")
    member = {"A": lambda r: r["role"] != "alania_replacement", "B": lambda r: r["role"] != "mms"}
    for dataset, keep in member.items():
        train = [r for r in rows if r["split"] == "train" and keep(r)]
        for group, names in run_e01.GROUPS.items():
            for when in WHEN:
                stored[f"{group.split()[0]}-{when}_{dataset}"] = run_e01.make_model().fit(run_e01.matrix(train, names, when), [r["label"] for r in train])
    FOLDER.mkdir(parents=True, exist_ok=True)
    joblib.dump(stored, FOLDER / "e01_models.joblib")
    print(len(stored), "E01 models reproduced and stored")


def test_rows():
    """Recording and text measurements of the clean arm, in manifest order."""
    _, good = load_inspected("full")
    known = {(r["source"], r["sample_id"]): r for r in good if r["split"] == "test"}
    known.update({(r["source"], r["sample_id"]): {k: float(v) if k.startswith(("before_", "after_")) else v for k, v in r.items()} for r in read_csv(MANIFESTS / "processed_xtts_features_f31aca48fefe.csv")})
    text = {(r["source"], r["pair_id"]): r["normalized_text"] for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test"}
    return [{**known[r["source"], r["sample_id"]], "text": run_e01.text_features(text["alania" if r["source"] == "xtts" else r["source"], r["pair_id"]])} for r in load_arm("clean")]


def score():
    """Probabilities of the clean test clips for every stored E01 model."""
    rows, groups = test_rows(), {g.split()[0]: n for g, n in run_e01.GROUPS.items()}
    found = {}
    for name, model in joblib.load(FOLDER / "e01_models.joblib").items():
        group, when = name.split("_")[0].split("-")
        found[name] = model.predict_proba(run_e01.matrix(rows, groups[group], when))[:, 1]
    return found


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        raise SystemExit(__doc__)
    prepare()
