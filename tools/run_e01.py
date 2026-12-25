"""E01: how well do recording and text shortcuts alone separate real from synthetic?

Logistic regression on a few nuisance measurements, before and after preprocessing, on
the same clips. This is a diagnostic, not a deepfake detector. Settings are fixed here
and were not tuned. Only training and validation clips are loaded; the test part is kept
for the final evaluation.
"""
import argparse
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_datasets as base
from data_common import read_csv, write_csv
from validate_preprocessing import FIGURES, MANIFESTS, REPORTS, load_inspected

SEED = 42
THRESHOLD = 0.5
BOOTSTRAP = 1000
AUDIO = ("duration", "leading_silence_s", "trailing_silence_s", "rms_dbfs", "active_rms_dbfs", "peak_dbfs", "bandwidth_hz")
TEXT = ("characters", "words", "mean_word_length", "vowel_share", "turkish_letter_share", "distinct_letter_share", "longest_word")
GROUPS = {"E01a audio": AUDIO, "E01b text": TEXT, "E01c combined": AUDIO + TEXT}


def text_features(text):
    """Counts and shares of the normalised text; no words or identities."""
    words, letters = text.split(), text.replace(" ", "")
    return {"characters": len(text), "words": len(words), "mean_word_length": len(letters) / len(words),
            "vowel_share": sum(c in "aeıioöuüâîû" for c in letters) / len(letters),
            "turkish_letter_share": sum(c in "çğışöü" for c in letters) / len(letters),
            "distinct_letter_share": len(set(letters)) / len(letters), "longest_word": max(map(len, words))}


def equal_error_rate(labels, scores):
    """EER where false alarms and misses cross, with linear interpolation."""
    false_alarm, hit, _ = roc_curve(labels, scores, drop_intermediate=False)
    miss = 1 - hit
    i = int(np.argmax(false_alarm >= miss))
    if i == 0:
        return float(false_alarm[0])
    before, after = miss[i - 1] - false_alarm[i - 1], miss[i] - false_alarm[i]
    weight = before / (before - after) if before != after else 0.0
    return float(false_alarm[i - 1] + weight * (false_alarm[i] - false_alarm[i - 1]))


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=5000, random_state=SEED))


def interval(labels, scores, clusters):
    """95% bootstrap interval of the AUC; whole real speakers (with their pairs) are drawn."""
    names, codes = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(len(names))]
    rng = np.random.default_rng(SEED)
    found = []
    for _ in range(BOOTSTRAP):
        index = np.concatenate([members[i] for i in rng.integers(0, len(names), len(names))])
        if 0 < labels[index].sum() < len(index):
            found.append(roc_auc_score(labels[index], scores[index]))
    return np.percentile(found, [2.5, 97.5])


def load():
    _, good = load_inspected("full")
    good = [r for r in good if r["split"] in ("train", "validation")]
    master = {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "split_master.csv")}
    speaker = {r["pair_id"]: r["speaker"] for r in master.values() if r["source"] == "common_voice"}
    for r in good:
        r["label"], r["cluster"] = int(r["source"] != "common_voice"), speaker[r["pair_id"]]
        r["text"] = text_features(master[r["source"], r["sample_id"]]["normalized_text"])
    return good


def matrix(rows, names, when):
    return np.array([[r["text"][n] if n in TEXT else r[f"{when}_{n}"] for n in names] for r in rows], dtype=float)


def run(rows):
    results, weights, curves = [], [], {}
    in_set = {"A": lambda r: r["role"] != "alania_replacement", "B": lambda r: r["role"] != "mms"}
    for dataset, member in in_set.items():
        train = [r for r in rows if r["split"] == "train" and member(r)]
        valid = [r for r in rows if r["split"] == "validation" and member(r)]
        subsets = {"own validation": valid, "common validation": [r for r in valid if r["role"] in ("real_core", "alania_core")]}
        if dataset == "A":
            subsets["MMS validation"] = [r for r in valid if r["role"] in ("real_swap", "mms")]
        for group, names in GROUPS.items():
            for when in ("before", "after"):
                model = make_model().fit(matrix(train, names, when), [r["label"] for r in train])
                weights += [{"dataset": dataset, "features": group, "preprocessing": when, "feature": n, "standardised_weight": round(float(w), 4)}
                            for n, w in zip(names, model[-1].coef_[0])]
                for subset, some in subsets.items():
                    labels = np.array([r["label"] for r in some])
                    scores = model.predict_proba(matrix(some, names, when))[:, 1]
                    guess = (scores >= THRESHOLD).astype(int)
                    tn, fp, fn, tp = confusion_matrix(labels, guess).ravel()
                    low, high = interval(labels, scores, [r["cluster"] for r in some])
                    curves[dataset, group, when, subset] = (labels, scores)
                    results.append({
                        "trained_on": dataset, "features": group, "preprocessing": when, "evaluated_on": subset,
                        "n_train": len(train), "n_real": int((labels == 0).sum()), "n_synthetic": int(labels.sum()),
                        "roc_auc": round(roc_auc_score(labels, scores), 4), "auc_ci_low": round(low, 4), "auc_ci_high": round(high, 4),
                        "eer": round(equal_error_rate(labels, scores), 4), "accuracy": round(accuracy_score(labels, guess), 4),
                        "f1": round(f1_score(labels, guess), 4), "true_real": tn, "false_alarm": fp, "miss": fn, "true_synthetic": tp})
    return results, weights, curves


def single_features(rows):
    """Validation AUC of each audio measurement alone (direction ignored). Descriptive only."""
    table = []
    for dataset, role in (("A", "alania_replacement"), ("B", "mms")):
        some = [r for r in rows if r["split"] == "validation" and r["role"] != role]
        labels = [r["label"] for r in some]
        for name in AUDIO + ("noise_floor_db", "band_6500_8000_db"):
            row = {"dataset": dataset, "feature": name, "used_in_E01": name in AUDIO}
            for when in ("before", "after"):
                auc = roc_auc_score(labels, [r[f"{when}_{name}"] for r in some])
                row[f"{when}_auc"] = round(max(auc, 1 - auc), 4)
            table.append(row)
    return table


def draw(results, path):
    plt = base.setup_plots()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for axis, dataset in zip(axes, "AB"):
        for shift, when, color, label in ((-0.12, "before", "#f47230", "Raw audio"), (0.12, "after", "#257de0", "After preprocessing")):
            for x, group in enumerate(GROUPS):
                r = next(r for r in results if (r["trained_on"], r["features"], r["preprocessing"], r["evaluated_on"]) == (dataset, group, when, "own validation"))
                axis.errorbar(x + shift, r["roc_auc"], yerr=[[r["roc_auc"] - r["auc_ci_low"]], [r["auc_ci_high"] - r["roc_auc"]]],
                              fmt="o", markersize=8, color=color, linewidth=2, label=label if not x else None)
                axis.annotate(f"{r['roc_auc']:.2f}", (x + shift, r["roc_auc"]), xytext=(8 if when == "after" else -8, 0),
                              textcoords="offset points", va="center", ha="left" if when == "after" else "right", fontsize=8)
        axis.axhline(0.5, color="#191919", linestyle="--", linewidth=0.8)
        axis.annotate("chance", (2.45, 0.5), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8)
        axis.set(xticks=range(3), xticklabels=["Audio nuisance", "Text only", "Combined"], ylim=(0.4, 1.03), xlim=(-0.5, 2.5))
        axis.set_title(f"Dataset {dataset}, validation part", loc="left")
        axis.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("ROC-AUC (95% interval)")
    figure.savefig(path)
    plt.close(figure)


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    rows = load()
    print(Counter((r["split"], r["source"]) for r in rows))
    results, weights, curves = run(rows)
    for (dataset, group, when, subset), (_, scores) in curves.items():  # Text cannot change with the audio.
        if group == "E01b text" and not np.array_equal(scores, curves[dataset, group, "before", subset][1]):
            raise SystemExit("Text-only scores changed with preprocessing.")
    print("text-only scores are identical before and after preprocessing")
    single = single_features(rows)
    write_csv(REPORTS / "e01_results.csv", results)
    write_csv(REPORTS / "e01_weights.csv", weights)
    write_csv(REPORTS / "e01_single_features.csv", single)
    draw(results, FIGURES / "e01_auc.png")
    for r in results + single:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()
