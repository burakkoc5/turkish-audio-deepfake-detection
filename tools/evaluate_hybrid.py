"""Validation results of M1-M6 next to the stored SVM-7 and CNN.

    score     logits of all validation clips, MMS included; refuses models that differ from the registry
    report    tables, paired comparisons, seed spread, error overlap, shortcut analysis and figures

Thresholds were frozen on common validation before the first MMS score. Nothing is trained
here, and test clips are never loaded.
"""
import argparse
from itertools import product
import json
import time

import numpy as np
from scipy.stats import spearmanr

import analyze_datasets as base
from hybrid_data import MODELS, Features
from data_common import read_csv, write_csv
from evaluate_svm import COLORS, FLOORS, MEASURES, floor_rates, rounded
from evaluate_cnn import Validation as Earlier
from evaluate_cnn import base_roc
from extract_features import SOURCES
from models import mlp, svm
from models.metrics import at_threshold, auc, equal_error_rate
from svm_data import MANIFESTS, PREDICTIONS, REPORTS, ROOT, file_hash, load_rows, pick
from train_hybrid import REGISTRY, SELECTION

FIGURES, SCORES = ROOT / "reports" / "figures", PREDICTIONS / "hybrid_validation_scores.npz"
POLICIES, SEEDS = ("default", "common_validation_eer"), (42, 43, 44)
NAMES = {"SVM-7": "Classical SVM (SVM-7)", "CNN": "Log-Mel CNN", "M1": "Classical LR (M1)", "M2": "WavLM LR (M2)", "M3": "Hybrid LR (M3)",
         "M4": "Classical MLP (M4)", "M5": "WavLM MLP (M5)", "M6": "Hybrid MLP (M6)"}
INK, BLUE, GREY = "#191919", "#257de0", "#8a8a8a"
SHADE = {"SVM-7": "#8a8a8a", "CNN": "#8a8a8a", "M1": "#f47230", "M4": "#f47230", "M2": "#00b894", "M5": "#00b894", "M3": "#257de0", "M6": "#257de0"}


def score():
    rows, features, found = load_rows(), Features(), {}
    rows, cache = [rows[i] for i in pick(rows, "validation")], {}
    layer = json.loads(SELECTION.read_text(encoding="utf-8"))["selected_layer"]
    registry = read_csv(REGISTRY)
    paths = {r["model_id"]: MODELS / f"{r['model_id']}{'.pt' if r['family'] == 'MLP' else '.joblib'}" for r in registry}
    if len(registry) != 24 or any(file_hash(paths[r["model_id"]]) != r["file_sha256"] for r in registry):
        raise SystemExit("the 24 registered models must exist unchanged before MMS is scored")
    for r in registry:
        if r["inputs"] not in cache:
            cache[r["inputs"]] = features.matrix(rows, r["inputs"], layer)
        x = cache[r["inputs"]]
        if r["family"] == "MLP":
            model, m = mlp.load(paths[r["model_id"]])
            run = lambda: mlp.logits(model, x, m["scaler_mean"], m["scaler_scale"])
        else:
            pipeline, _ = svm.load(paths[r["model_id"]])
            run = lambda: svm.scores(pipeline, x)
        run()
        start = time.perf_counter()
        found[r["model_id"]] = run()
        found[f"{r['model_id']}|ms"] = 1000 * (time.perf_counter() - start) / len(x)
    np.savez(SCORES, **found)
    print(f"scored {len(registry)} models on {len(rows)} validation clips")


def model_id(name, d, seed=42):
    return {"SVM-7": f"SVM-7_{d}", "CNN": f"CNN_{d}_seed{seed}"}.get(name) or (f"{name}_{d}" if name in ("M1", "M2", "M3") else f"{name}_{d}_seed{seed}")


class Validation(Earlier):
    """Adds M1-M6 to the clips, stored scores, thresholds and bootstrap draws of evaluate_cnn.py."""

    def __init__(self):
        super().__init__()
        self.registry = {r["model_id"]: r for r in read_csv(REGISTRY)}
        for k, value in np.load(SCORES).items():
            if k.endswith("|ms"):
                self.milliseconds[k[:-3]] = float(value)
            else:
                self.scores[k], self.thresholds[k] = value, float(self.registry[k]["threshold_common_validation_eer"])

    def part(self, subset, model):
        k = self.member[subset]
        return self.labels[k], self.scores[model][k]

    def metrics(self, model, subset, policy):
        y, s = self.part(subset, model)
        return at_threshold(y, s, self.threshold(model, policy))


def results(v, seeds):
    table = []
    for model, r in v.registry.items():
        if int(r["seed"]) not in seeds:
            continue
        for subset in ("common", f"own_{r['dataset']}", "mms"):
            y, s = v.part(subset, model)
            low, high = v.bootstrap[subset].interval(s)
            for policy in POLICIES:
                found = v.metrics(model, subset, policy)
                table.append({"model": model.split("_")[0], "model_id": model, "family": r["family"], "inputs": r["inputs"], "trained_on": r["dataset"], "seed": r["seed"], "evaluated_on": subset.split("_")[0],
                              "mms_generator_seen_in_training": int(r["dataset"] == "A"), "n_human": int((y == 0).sum()), "n_synthetic": int(y.sum()),
                              **rounded({"roc_auc": auc(y, s), "auc_ci_low": low, "auc_ci_high": high, "eer": equal_error_rate(y, s), "bce_loss": mlp.bce(y, s)}, 5),
                              "threshold_policy": policy, "threshold": round(v.threshold(model, policy), 6), **rounded(found),
                              "threshold_transfer_gap": round(1 - equal_error_rate(y, s) - found["balanced_accuracy"], 4),  # Loss at this threshold against the ranking's own EER point.
                              "score_p5_synthetic": round(float(np.percentile(s[y == 1], 5)), 3), "score_median_synthetic": round(float(np.median(s[y == 1])), 3), "score_median_human": round(float(np.median(s[y == 0])), 3),
                              "parameters": r["parameters"], "train_seconds": round(float(r["train_seconds"]), 3), "classifier_ms_per_clip": round(v.milliseconds[model], 4)})
    return table


def seed_table(v):
    table = []
    for name, d, subset in product(("M4", "M5", "M6", "CNN"), "AB", ("common", "mms")):
        rows = []
        for seed in SEEDS:
            model = model_id(name, d, seed)
            y, s = v.part(subset, model)
            zero, frozen = (v.metrics(model, subset, p) for p in POLICIES)
            rows.append({"roc_auc": auc(y, s), "eer": equal_error_rate(y, s), "bce_loss": mlp.bce(y, s), "fnr_default": zero["fnr"], "fnr_frozen": frozen["fnr"], "fpr_default": zero["fpr"],
                         "fpr_frozen": frozen["fpr"], "balanced_accuracy_default": zero["balanced_accuracy"], "balanced_accuracy_frozen": frozen["balanced_accuracy"]})
        x = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        lines = [*zip(SEEDS, rows), *((n, {k: float(f(q)) for k, q in x.items()}) for n, f in (("mean", np.mean), ("sample_sd", lambda q: q.std(ddof=1)), ("min", np.min), ("max", np.max)))]
        table += [{"model": name, "trained_on": d, "evaluated_on": subset, "seed": n, **{k: round(q, 5) for k, q in r.items()}} for n, r in lines]
    return table


def difference(v, subset, first, second):
    """Paired differences first - second with 95% intervals over the same bootstrap draws."""
    b, (y, s), (_, t) = v.bootstrap[subset], v.part(subset, first), v.part(subset, second)
    low, high = b.interval(s, t)
    found = [("roc_auc", auc(y, s), auc(y, t), low, high)]
    for policy, tag in zip(POLICIES, ("default", "frozen")):
        (fp, fn), (gp, gn) = b.rates(s, v.threshold(first, policy)), b.rates(t, v.threshold(second, policy))
        x, z = v.metrics(first, subset, policy), v.metrics(second, subset, policy)
        for key, draws in (("fnr", fn - gn), ("balanced_accuracy", (gp + gn - fp - fn) / 2)):
            found.append((f"{key}_{tag}", x[key], z[key], *np.percentile(draws, [2.5, 97.5])))
    return found


COMPARISONS = (("C1", "M6", "M5"), ("C2", "M6", "M4"), ("C3", "M3", "M2"), ("C4", "M3", "M1"), ("C5", "M6", "SVM-7"), ("C6", "M6", "CNN"))


def comparisons(v):
    table = []

    def add(label, first, second, d, subset, seed):
        for metric, x, z, low, high in difference(v, subset, first, second):
            table.append({"comparison": label, "first": first, "second": second, "trained_on": d, "evaluated_on": subset, "seed": seed, "main_result": int(seed == 42), "metric": metric,
                          **rounded({"first_value": x, "second_value": z, "difference": x - z, "ci_low": float(low), "ci_high": float(high)}, 5)})

    for (label, a, b), d, subset, seed in product(COMPARISONS, "AB", ("common", "mms"), SEEDS):
        if seed == 42 or a == "M6":  # Logistic regressions have no seed repeats; SVM-7 is the same model for every seed.
            add(label, model_id(a, d, seed), model_id(b, d, seed), d, subset, seed)
    for name, subset in product(NAMES, ("common", "mms")):
        add("C7", model_id(name, "A"), model_id(name, "B"), "A - B", subset, 42)
    return table


def overlap(v):
    """Errors on the 100 MMS clips of models trained on B."""
    k = v.source == "mms"
    missed = lambda name, policy, seed=42: v.scores[m := model_id(name, "B", seed)][k] < v.threshold(m, policy)
    four, table = ("SVM-7", "CNN", "M5", "M6"), []
    for policy in POLICIES:
        found = {n: missed(n, policy) for n in NAMES}
        for i, a in enumerate(four):
            for b in four[i + 1:]:
                x, z = found[a], found[b]
                table.append({"analysis": "pair", "threshold_policy": policy, "models": f"{a} + {b}", "seed": 42, "both_correct": int((~x & ~z).sum()), "both_missed": int((x & z).sum()),
                              "only_first_missed": int((x & ~z).sum()), "only_second_missed": int((~x & z).sum())})
        for pattern in product((0, 1), repeat=4):
            hit = np.all([found[n] == bool(p) for n, p in zip(four, pattern)], axis=0)
            if hit.any():
                table.append({"analysis": "pattern", "threshold_policy": policy, "models": "missed by: " + (" + ".join(n for n, p in zip(four, pattern) if p) or "none"), "seed": 42, "clips": int(hit.sum())})
    shared = missed("SVM-7", "default") & missed("CNN", "default")
    for name, policy in product(("M1", "M2", "M3", "M4", "M5", "M6"), POLICIES):
        for seed in SEEDS if name in ("M4", "M5", "M6") else (42,):
            x = missed(name, policy, seed)
            table.append({"analysis": "clips missed by both SVM-7 and CNN at threshold 0", "threshold_policy": policy, "models": name, "seed": seed, "clips": int(shared.sum()),
                          "caught": int((shared & ~x).sum()), "all_missed": int(x.sum())})
    keys = list(dict.fromkeys(c for r in table for c in r))
    return [{c: r.get(c, "") for c in keys} for r in table], {p: np.sum([missed(n, p) for n in four], axis=0) for p in POLICIES}


def shortcuts(v):
    measured = {(r["source"], r["sample_id"]): r for r in read_csv(next(MANIFESTS.glob("processed_full_features_*.csv")))}
    floors = np.array([floor_rates(r) for r in v.rows])
    values = {n: np.array([float(measured[r["source"], r["sample_id"]][c]) for r in v.rows]) for n, c in MEASURES.items()}
    values.update({n: floors[:, i] for i, n in enumerate(FLOORS)})
    table = []
    for name, d in product(NAMES, "AB"):
        model = model_id(name, d)
        for source in (*SOURCES, "all pooled"):
            k = np.ones(len(v.rows), bool) if source == "all pooled" else v.source == source
            table.append({"model_id": model, "source": source, "clips": int(k.sum()),
                          **{n: round(float(spearmanr(x[k], v.scores[model][k]).statistic), 3) if np.ptp(x[k]) else "" for n, x in values.items()}})
    return table, values


def hard_clips(v, count, values):
    """Medians of recording measures for MMS clips missed by all four models against the others."""
    k, table = v.source == "mms", []
    for policy, missed in count.items():
        for name, some in (("missed by all four", missed == 4), ("missed by one to three", (missed > 0) & (missed < 4)), ("missed by none", missed == 0)):
            table.append({"threshold_policy": policy, "group": name, "clips": int(some.sum()), **{n: round(float(np.median(x[k][some])), 4) if some.any() else "" for n, x in values.items()}})
    return table


def all_models(v):
    table = []
    for name, d in product(NAMES, "AB"):
        model, row = model_id(name, d), {}
        for subset in ("common", "mms"):
            y, s = v.part(subset, model)
            zero, frozen = (v.metrics(model, subset, p) for p in POLICIES)
            low, high = v.bootstrap[subset].interval(s)
            row.update({f"{subset}_{q}": x for q, x in rounded({"auc": auc(y, s), "auc_ci_low": low, "auc_ci_high": high, "eer": equal_error_rate(y, s)}, 5).items()})
            row.update({f"{subset}_{q}_{p}": m[c] for p, m in (("default", zero), ("frozen", frozen)) for q, c in (("missed", "miss"), ("false_alarms", "false_alarm"))})
        table.append({"model": name, "description": NAMES[name], "trained_on": d, "mms_generator_seen_in_training": int(d == "A"), "seed": 42, **row})
    return table


def draw(v, seeds, table, count):
    plt = base.setup_plots()
    from matplotlib.lines import Line2D
    save = lambda figure, name: (figure.savefig(FIGURES / f"hybrid_{name}.png"), plt.close(figure))

    probes = read_csv(REPORTS / "wavlm_layer_selection.csv")
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    layers = [3, 6, 9, 12]
    for d, marker in zip("AB", "os"):
        axis.plot(range(4), [float(next(p["common_bce"] for p in probes if (int(p["layer"]), p["trained_on"]) == (k, d))) for k in layers], color="#c4c4c4", marker=marker, linewidth=1.5, label=f"Trained on {d}")
    mean = [float(next(p["mean_common_bce"] for p in probes if int(p["layer"]) == k)) for k in layers]
    axis.plot(range(4), mean, color=BLUE, marker="D", linewidth=2, label="Mean of A and B (criterion)")
    for i, value in enumerate(mean):
        axis.annotate(f"{value:.4f}", (i, value), xytext=(8, 6), textcoords="offset points", fontsize=8)
    axis.set(xticks=range(4), xticklabels=["3 (selected)" if k == 3 else "12 (reference)" if k == 12 else k for k in layers], xlabel="WavLM Transformer layer", ylabel="Common-validation BCE, log scale", yscale="log", xlim=(-0.2, 3.5))
    axis.legend(fontsize=8, loc="lower right")
    save(figure, "layer_selection")

    order = list(reversed(NAMES))
    find = lambda name, d: next(r for r in table if (r["model"], r["trained_on"]) == (name, d))

    def dots(axis, key, d, label=True):
        for y, name in enumerate(order):
            r = find(name, d)
            axis.plot([r[f"{key}_auc_ci_low"], r[f"{key}_auc_ci_high"]], [y, y], color="#c4c4c4", linewidth=3, zorder=1)
            axis.plot(r[f"{key}_auc"], y, "o", color=SHADE[name], markersize=8, zorder=2)
            axis.annotate(f"{r[f'{key}_auc']:.4f}", (r[f"{key}_auc"], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        axis.set(yticks=range(len(order)), yticklabels=[NAMES[n] for n in order], ylim=(-0.5, len(order) - 0.3), xlabel="ROC-AUC (95% interval)")
        axis.margins(x=0.14)

    figure, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("common", "mms"), ("Common validation", "MMS validation (generator not seen)")):
        dots(axis, key, "B")
        axis.set_title(f"Trained on B: {title}", loc="left")
    save(figure, "model_comparison")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for axis, d in zip(axes, "AB"):
        for y, name in enumerate(order):
            x = [find(name, d)[f"mms_missed_{p}"] for p in ("default", "frozen")]
            axis.plot(x, [y, y], color="#c4c4c4", linewidth=2, zorder=1)
            axis.plot(x[0], y, "o", color=SHADE[name], markersize=9, zorder=2)
            axis.plot(x[1], y, "D", color=SHADE[name], markerfacecolor="white", markersize=8, zorder=3)
            axis.annotate(f"{x[0]} / {x[1]}", (max(x), y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set(yticks=range(len(order)), yticklabels=[NAMES[n] for n in order], ylim=(-0.5, len(order) - 0.5), xlim=(-3, 115), xticks=range(0, 101, 20), xlabel="Missed MMS clips out of 100")
        axis.set_title(f"Trained on {d} (MMS {'seen' if d == 'A' else 'not seen'})", loc="left")
    figure.legend(handles=[Line2D([], [], linestyle="", marker="o", color=INK, markersize=8, label="Threshold 0"),
                           Line2D([], [], linestyle="", marker="D", color=INK, markerfacecolor="white", markersize=7, label="EER threshold frozen on common validation")], loc="outside lower center", ncols=2, fontsize=8)
    save(figure, "threshold_mms")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for axis, family, names in zip(axes, ("Logistic regression", "MLP"), (("M1", "M2", "M3"), ("M4", "M5", "M6"))):
        for name in ("SVM-7", "CNN", *names):
            y, s = v.part("mms", model_id(name, "B"))
            axis.plot(*base_roc(y, s), color=SHADE[name], linestyle="--" if name == "CNN" else "-", linewidth=2, label=f"{NAMES[name]}, AUC {auc(y, s):.4f}")
        axis.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.01, 1), ylim=(0, 1.01))
        axis.set_title(f"MMS validation, trained on B: {family}", loc="left")
        axis.legend(loc="lower right", fontsize=8)
    save(figure, "roc_mms")

    figure, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for line, d in zip(axes, "AB"):
        for axis, name in zip(line, ("M4", "M5", "M6")):
            s = v.scores[model_id(name, d)]
            bins = np.linspace(-np.abs(s).max(), np.abs(s).max(), 51)
            for source in SOURCES:
                share = 100 * np.histogram(s[v.source == source], bins)[0] / (v.source == source).sum()
                axis.stairs(share, bins, color=COLORS[source][0], alpha=0.12, fill=True)
                axis.stairs(share, bins, color=COLORS[source][0], linewidth=1.6, label=COLORS[source][1])
            axis.axvline(0, color=INK, linewidth=0.8, linestyle="--")
            axis.set(xlabel="Logit", ylabel="Clips (%)")
            axis.set_title(f"{NAMES[name]}, trained on {d} (MMS {'seen' if d == 'A' else 'not seen'})", loc="left")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "scores")

    history = [r for r in read_csv(REPORTS / "hybrid_training_history.csv") if r["seed"] == "42"]
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True, layout="constrained")
    for line, d in zip(axes, "AB"):
        for axis, name in zip(line, ("M4", "M5", "M6")):
            some = [r for r in history if r["model_id"] == model_id(name, d)]
            x = [int(r["epoch"]) for r in some]
            for key, color, label in (("train_loss", GREY, "Training (8,000)"), ("common_loss", BLUE, "Common validation (800)")):
                axis.plot(x, [max(float(r[key]), 1e-6) for r in some], color=color, linewidth=2, marker="o", markersize=3, label=label)
            best = next(int(r["epoch"]) for r in some if r["selected"] == "1")
            axis.axvline(best, color=INK, linewidth=0.8, linestyle="--", label=f"Selected epoch ({best})")
            axis.set(xlabel="Epoch", ylabel="BCE loss", yscale="log", xticks=x[::2])
            axis.set_title(f"{NAMES[name]}, trained on {d}", loc="left")
            axis.legend(fontsize=7)
    save(figure, "training_loss")

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("fnr_default", "fnr_frozen"), ("Threshold 0", "Frozen EER threshold")):
        for y, name in enumerate(("M6", "M5", "M4", "CNN")):
            x = {r["seed"]: 100 * r[key] for r in seeds if (r["model"], r["trained_on"], r["evaluated_on"]) == (name, "B", "mms")}
            axis.plot([x["min"], x["max"]], [y, y], color="#c4c4c4", linewidth=3, zorder=1)
            for (seed, marker), shift in zip(((42, "o"), (43, "s"), (44, "^")), (0.0, 0.0, 0.0)):
                axis.plot(x[seed], y + shift, marker, color=SHADE[name], markerfacecolor=SHADE[name] if seed == 42 else "white", markersize=8, zorder=3 if seed == 42 else 2)
            axis.annotate("  ".join(f"{x[s]:.0f}" for s in SEEDS), (x["max"], y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set(yticks=range(4), yticklabels=[NAMES[n] for n in ("M6", "M5", "M4", "CNN")], ylim=(-0.5, 3.5), xlim=(-3, 115), xlabel="Missed MMS clips out of 100, trained on B")
        axis.set_title(title, loc="left")
    figure.legend(handles=[Line2D([], [], linestyle="", marker=m, color=INK, markerfacecolor=INK if s == 42 else "white", markersize=7, label=f"Seed {s}{' (main)' if s == 42 else ''}") for s, m in ((42, "o"), (43, "s"), (44, "^"))],
                  loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "seeds")

    figure, axis = plt.subplots(figsize=(12, 4), layout="constrained")
    boxes = [(0, 1.3, "Waveform\n16 kHz, preprocessed", "#e6e6e6"), (1.9, 2.0, "Frozen WavLM Base Plus\nTransformer layer 3\n(T x 768)", "#d5f3ec"), (3.8, 2.0, "Temporal mean + std\n1536 values", "#d5f3ec"),
             (1.9, 0.6, "Classical features\nMFCC, LFCC, LPC", "#fde3d6"), (3.8, 0.6, "Clip statistics\n282 values", "#fde3d6"), (5.7, 1.3, "Concatenate: 1818 values\nstandardise each column\n(training statistics)", "#e6e6e6"),
             (7.6, 1.3, "Linear 128, ReLU\ndropout 0.30\nLinear 32, ReLU\ndropout 0.20", "#cfe2f8"), (9.5, 1.3, "Linear 1\nraw logit", "#cfe2f8")]
    for x, y, text, color in boxes:
        axis.add_patch(plt.Rectangle((x, y - 0.45), 1.55, 0.9, facecolor=color, edgecolor=INK, linewidth=0.8))
        axis.text(x + 0.775, y, text, ha="center", va="center", fontsize=8)
    for a, b in ((0, 1), (0, 3), (1, 2), (3, 4), (2, 5), (4, 5), (5, 6), (6, 7)):
        axis.annotate("", (boxes[b][0], boxes[b][1]), (boxes[a][0] + 1.55, boxes[a][1]), arrowprops={"arrowstyle": "->", "color": INK})
    axis.set(xlim=(-0.1, 11.2), ylim=(0, 2.6))
    axis.axis("off")
    axis.set_title("Hybrid MLP (M6). Only the blue part is trained.", loc="left")
    save(figure, "architecture")

    k, four = v.source == "mms", ("SVM-7", "CNN", "M5", "M6")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for axis, policy, title in zip(axes, POLICIES, ("Threshold 0", "Frozen EER threshold")):
        found = [v.scores[m := model_id(n, "B")][k] < v.threshold(m, policy) for n in four]
        grid = np.array([[int((a & b).sum()) for b in found] for a in found])
        axis.imshow(grid, cmap="Blues", vmin=0, vmax=100)
        for i, j in product(range(4), range(4)):
            axis.text(j, i, grid[i, j], ha="center", va="center", color="white" if grid[i, j] > 50 else INK)
        axis.set(xticks=range(4), xticklabels=["SVM-7", "CNN", "WavLM MLP", "Hybrid MLP"], yticks=range(4), yticklabels=["SVM-7", "CNN", "WavLM MLP", "Hybrid MLP"])
        axis.set_title(f"{title}: MMS clips missed by both (of 100)", loc="left")
        axis.grid(False)
    save(figure, "error_overlap")


def report():
    v = Validation()
    main, seeds, versus = results(v, {42}), seed_table(v), comparisons(v)
    shared, count = overlap(v)
    relation, values = shortcuts(v)
    table, hard = all_models(v), hard_clips(v, count, values)
    for name, content in (("hybrid_results", main), ("hybrid_seed_results", seeds), ("hybrid_comparisons", versus), ("hybrid_error_overlap", shared), ("hybrid_hard_clips", hard),
                          ("hybrid_shortcut_correlations", relation), ("model_comparison", table)):
        write_csv(REPORTS / f"{name}.csv", content)
    draw(v, seeds, table, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("score", "report"))
    {"score": score, "report": report}[parser.parse_args().stage]()
