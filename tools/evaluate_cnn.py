"""Score the finished CNNs and compare them with the stored SVM-7 baseline.

    score     logits of all validation clips, including MMS, after checkpoint selection
    report    tables, paired comparisons, shortcut analysis and figures

SVM scores are read from train_svm.py output; nothing is trained here. Test clips are never loaded.
"""
import argparse
import time

import numpy as np
from scipy.stats import spearmanr
import torch

import analyze_datasets as base
from data_common import read_csv, write_csv
from evaluate_svm import COLORS, FLOORS, MEASURES, base_roc, floor_rates, rounded
from extract_features import SOURCES
from models import cnn
from models.metrics import ClusterBootstrap, at_threshold, auc, equal_error_rate
from models.svm import load_config as svm_config
from svm_data import MANIFESTS, PREDICTIONS, REPORTS, ROOT, SUBSETS, load_rows, pick
from train_cnn import HISTORY, MODELS, load_log_mels, loss_of

FIGURES = ROOT / "reports" / "figures"
SCORES = PREDICTIONS / "cnn_validation_scores.npz"
MAIN = ("SVM-7_A", "SVM-7_B", "CNN_A_seed42", "CNN_B_seed42")
POLICIES = ("default", "common_validation_eer")
LABEL = {"SVM-7_A": "SVM, trained on A", "SVM-7_B": "SVM, trained on B", "CNN_A_seed42": "CNN, trained on A", "CNN_B_seed42": "CNN, trained on B"}


def score():
    rows = load_rows()
    rows = [rows[i] for i in pick(rows, "validation")]
    matrices, found = load_log_mels(rows), {}
    for path in sorted(MODELS.glob("*.pt")):
        model, m = cnn.load(path)
        torch.set_num_threads(m["threads"])
        start = time.perf_counter()
        found[m["model_id"]] = cnn.logits(model, matrices, (m["band_mean"], m["band_std"]))
        found[f"{m['model_id']}|ms"] = 1000 * (time.perf_counter() - start) / len(rows)
        print(m["model_id"], f"{found[m['model_id'] + '|ms']:.2f} ms per clip in batches of 64")
    np.savez(SCORES, **found)


class Validation:
    def __init__(self):
        rows = load_rows()
        self.rows = [rows[i] for i in pick(rows, "validation")]
        self.labels, self.source = np.array([r["label"] for r in self.rows]), np.array([r["source"] for r in self.rows])
        role = np.array([r["role"] for r in self.rows])
        self.member = {name: np.isin(role, roles) for name, roles in SUBSETS.items()}
        # MMS has one voice, so each of its clips is its own cluster.
        self.cluster = np.array([r["sample_id"] if r["source"] == "mms" else r["speaker"] for r in self.rows])
        raw = dict(np.load(SCORES))
        self.milliseconds = {k.split("|")[0]: float(v) for k, v in raw.items() if "|" in k}
        self.scores = {k: v for k, v in raw.items() if "|" not in k}
        self.meta = {k: cnn.load(MODELS / f"{k}.pt")[1] for k in self.scores}
        self.thresholds = {k: m["decision_thresholds"]["common_validation_eer"] for k, m in self.meta.items()}
        svm_scores, registry = np.load(PREDICTIONS / "svm_validation_scores.npz"), {r["model_id"]: r for r in read_csv(REPORTS / "svm_model_registry.csv")}
        for k in ("SVM-7_A", "SVM-7_B"):
            self.scores[k], self.thresholds[k] = svm_scores[k], float(registry[k]["threshold_common_validation_eer"])
        b = svm_config()
        self.bootstrap = {n: ClusterBootstrap(self.labels[m], self.cluster[m], b["bootstrap"]["draws"], b["seed"]) for n, m in self.member.items()}

    def threshold(self, model, policy):
        return 0.0 if policy == "default" else self.thresholds[model]


def dataset_of(model):
    return model.split("_")[1]


def results(v):
    table = []
    for model, m in v.meta.items():
        for subset in ("common", f"own_{m['dataset']}", "mms"):
            k = v.member[subset]
            y, s = v.labels[k], v.scores[model][k]
            low, high = v.bootstrap[subset].interval(s)
            for policy in POLICIES:
                table.append({"model_id": model, "trained_on": m["dataset"], "seed": m["seed"], "main_result": int(m["seed"] == 42), "evaluated_on": subset.split("_")[0],
                              "n_human": int((y == 0).sum()), "n_synthetic": int(y.sum()),
                              **rounded({"roc_auc": auc(y, s), "auc_ci_low": low, "auc_ci_high": high, "eer": equal_error_rate(y, s), "bce_loss": loss_of(y, s)}, 5),
                              "threshold_policy": policy, "threshold": round(v.threshold(model, policy), 6), **rounded(at_threshold(y, s, v.threshold(model, policy))),
                              "parameters": m["parameters"], "checkpoint_epoch": m["checkpoint_epoch"], "epochs_run": m["epochs_run"],
                              "training_seconds": round(m["training_seconds"]), "inference_ms_per_clip": round(v.milliseconds[model], 2)})
    return table


def by_source(v):
    table = []
    for model, s in v.scores.items():
        for source in SOURCES:
            k = v.source == source
            for policy in POLICIES:
                wrong = (s[k] >= v.threshold(model, policy)) != v.labels[k].astype(bool)
                table.append({"model_id": model, "trained_on": dataset_of(model), "source": source,
                              "generator_seen_in_training": "" if source == "common_voice" else int(source == "alania" or dataset_of(model) == "A"),
                              "error": "false alarm" if source == "common_voice" else "miss", "threshold_policy": policy, "clips": int(k.sum()),
                              "errors": int(wrong.sum()), "error_rate": round(float(wrong.mean()), 4), "score_p5": round(float(np.percentile(s[k], 5)), 3),
                              "median_score": round(float(np.median(s[k])), 3), "score_p95": round(float(np.percentile(s[k], 95)), 3)})
    return table


def comparison(v):
    """SVM-7 against the main CNN on the same clips, one line per training set, subset and threshold."""
    e01 = {(r["trained_on"], {"common validation": "common", "own validation": "own", "MMS validation": "mms"}[r["evaluated_on"]]): r["roc_auc"]
           for r in read_csv(REPORTS / "e01_results.csv") if (r["features"], r["preprocessing"]) == ("E01a audio", "after")}
    table = []
    for d in "AB":
        first, second = f"SVM-7_{d}", f"CNN_{d}_seed42"
        for subset in ("common", f"own_{d}", "mms"):
            k = v.member[subset]
            y, a, b = v.labels[k], v.scores[first][k], v.scores[second][k]
            low, high = v.bootstrap[subset].interval(b, a)
            for policy in POLICIES:
                ta, tb = v.threshold(first, policy), v.threshold(second, policy)
                x, z = (a >= ta) == y.astype(bool), (b >= tb) == y.astype(bool)
                ma, mb = at_threshold(y, a, ta), at_threshold(y, b, tb)
                table.append({"trained_on": d, "evaluated_on": subset.split("_")[0], "clips": len(y), "e01_auc": e01.get((d, subset.split("_")[0]), ""),
                              **rounded({"svm_auc": auc(y, a), "cnn_auc": auc(y, b), "cnn_minus_svm": auc(y, b) - auc(y, a), "ci_low": low, "ci_high": high}, 5),
                              **rounded({"svm_eer": equal_error_rate(y, a), "cnn_eer": equal_error_rate(y, b)}), "threshold_policy": policy,
                              **rounded({f"{n}_{q}": m[q] for n, m in (("svm", ma), ("cnn", mb)) for q in ("balanced_accuracy", "fpr", "fnr")}),
                              "both_correct": int((x & z).sum()), "both_wrong": int((~x & ~z).sum()), "only_svm_correct": int((x & ~z).sum()), "only_cnn_correct": int((~x & z).sum())})
    return table


def training_set_effect(v):
    """A minus B for the CNN (E06), and repeats."""
    table = []
    for seed in sorted({m["seed"] for m in v.meta.values()}):
        a, b = f"CNN_A_seed{seed}", f"CNN_B_seed{seed}"
        if a in v.scores and b in v.scores:
            for subset in ("common", "mms"):
                k = v.member[subset]
                low, high = v.bootstrap[subset].interval(v.scores[a][k], v.scores[b][k])
                table.append({"seed": seed, "evaluated_on": subset, **rounded({"auc_a": auc(v.labels[k], v.scores[a][k]), "auc_b": auc(v.labels[k], v.scores[b][k]),
                              "a_minus_b": auc(v.labels[k], v.scores[a][k]) - auc(v.labels[k], v.scores[b][k]), "ci_low": low, "ci_high": high}, 5)})
    return table


def shortcuts(v):
    """Spearman correlation of each main score with recording measures, inside every source."""
    measured = {(r["source"], r["sample_id"]): r for r in read_csv(next(MANIFESTS.glob("processed_full_features_*.csv")))}
    floors = np.array([floor_rates(r) for r in v.rows])
    values = {n: np.array([float(measured[r["source"], r["sample_id"]][c]) for r in v.rows]) for n, c in MEASURES.items()}
    values.update({n: floors[:, i] for i, n in enumerate(FLOORS)})
    table = []
    for model in MAIN:
        for source in (*SOURCES, "all pooled"):
            k = np.ones(len(v.rows), bool) if source == "all pooled" else v.source == source
            table.append({"model_id": model, "source": source, "clips": int(k.sum()),
                          **{n: round(float(spearmanr(x[k], v.scores[model][k]).statistic), 3) if np.ptp(x[k]) else "" for n, x in values.items()}})
    return table


STYLE = {"SVM": "#8a8a8a", "CNN": "#257de0"}


def draw_architecture(plt, config):
    figure, axis = plt.subplots(figsize=(12, 2.9), layout="constrained")
    channels, bands = config["architecture"]["channels"], config["architecture"]["bands"]
    boxes = [("Log-Mel input\nstandardised\nper band", f"1 x {bands} x T", "#e6e6e6")]
    for i, c in enumerate(channels, 1):
        boxes.append((f"Block {i}\nconv 3x3\nmasked batch norm\nReLU, max pool 2x2", f"{c} x {bands // 2 ** i} x T/{2 ** i}", "#cfe2f8"))
    boxes += [("Masked global\naverage pooling", f"{channels[-1]}", "#e6e6e6"), (f"Dropout {config['architecture']['dropout']:.2f}\nlinear", "1 logit", "#e6e6e6")]
    for i, (text, shape, color) in enumerate(boxes):
        axis.add_patch(plt.Rectangle((i * 1.5, 0), 1.2, 1, facecolor=color, edgecolor="#191919", linewidth=0.8))
        axis.text(i * 1.5 + 0.6, 0.5, text, ha="center", va="center", fontsize=8)
        axis.text(i * 1.5 + 0.6, -0.16, shape, ha="center", va="center", fontsize=8)
        if i:
            axis.annotate("", (i * 1.5, 0.5), (i * 1.5 - 0.3, 0.5), arrowprops={"arrowstyle": "->", "color": "#191919"})
    axis.set(xlim=(-0.1, len(boxes) * 1.5 - 0.2), ylim=(-0.35, 1.15))
    axis.axis("off")
    axis.set_title("Compact CNN; sizes are channels x bands x frames. The frame mask is applied before every convolution.", loc="left")
    figure.savefig(FIGURES / "cnn_architecture.png")
    plt.close(figure)


def draw(v, table, sources, versus):
    plt = base.setup_plots()
    draw_architecture(plt, cnn.load_config())
    save = lambda figure, name: (figure.savefig(FIGURES / f"cnn_{name}.png"), plt.close(figure))
    history = [r for r in read_csv(HISTORY) if r["seed"] == "42"]
    for name, title, keys in (("loss", "BCE loss", ("train_loss_eval", "common_loss")), ("auc", "ROC-AUC", ("train_auc_eval", "common_auc"))):
        figure, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained")
        for axis, d in zip(axes, "AB"):
            some = [r for r in history if r["dataset"] == d]
            x = [int(r["epoch"]) for r in some]
            for key, color, label in zip(keys, ("#8a8a8a", "#257de0"), ("Training clips (fixed 800)", "Common validation (800)")):
                axis.plot(x, [float(r[key]) for r in some], color=color, linewidth=2, marker="o", markersize=4, label=label)
            best = next(int(r["epoch"]) for r in some if r["selected"] == "1")
            axis.axvline(best, color="#191919", linewidth=0.8, linestyle="--", label=f"Selected epoch ({best})")
            axis.set(xlabel="Epoch", xticks=x[::max(1, len(x) // 12)])
            axis.set_title(f"CNN trained on {d}", loc="left")
            axis.legend(fontsize=8)
        axes[0].set_ylabel(f"{title}, evaluation mode")
        if name == "loss":
            axes[0].set_yscale("log")
        save(figure, f"history_{name}")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for axis, subset, title in zip(axes, ("common", "mms"), ("Common validation (400 + 400), zoomed", "MMS validation (100 + 100)")):
        k = v.member[subset]
        for model in MAIN:
            axis.plot(*base_roc(v.labels[k], v.scores[model][k]), color=STYLE[model[:3]], linestyle="-" if dataset_of(model) == "A" else "--", linewidth=2,
                      label=f"{LABEL[model]}, AUC {auc(v.labels[k], v.scores[model][k]):.4f}")
        axis.set(xlabel="False positive rate", ylabel="True positive rate", **({"xlim": (-0.001, 0.05), "ylim": (0.95, 1.001)} if subset == "common" else {"xlim": (-0.01, 1), "ylim": (0, 1.01)}))
        axis.set_title(title, loc="left")
        axis.legend(loc="lower right", fontsize=8)
    save(figure, "roc")

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, layout="constrained")
    for axis, subset, title in zip(axes, ("common", "mms"), ("Common validation", "MMS validation")):
        k = v.member[subset]
        for y, model in enumerate(reversed(MAIN)):
            low, high = v.bootstrap[subset].interval(v.scores[model][k])
            axis.plot([low, high], [y, y], color="#c4c4c4", linewidth=3, zorder=1)
            value = auc(v.labels[k], v.scores[model][k])
            axis.plot(value, y, "o", color=STYLE[model[:3]], markersize=8, zorder=2)
            axis.annotate(f"{value:.4f}", (value, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        axis.set(yticks=range(4), yticklabels=[LABEL[m] for m in reversed(MAIN)], ylim=(-0.5, 3.6), xlabel="ROC-AUC (95% interval)")
        axis.set_title(title, loc="left")
        axis.margins(x=0.12)
    save(figure, "svm_comparison")

    find = lambda model, source, policy: next(r for r in sources if (r["model_id"], r["source"], r["threshold_policy"]) == (model, source, policy))
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, layout="constrained")
    for axis, source, title in zip(axes, SOURCES, ("Common Voice: false positive rate", "Alania: false negative rate", "MMS: false negative rate")):
        for y, model in enumerate(reversed(MAIN)):
            r = find(model, source, "default")
            axis.barh(y, 100 * r["error_rate"], height=0.55, color=STYLE[model[:3]])
            axis.annotate(f"{r['errors']}/{r['clips']}", (100 * r["error_rate"], y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set(yticks=range(4), yticklabels=[LABEL[m] for m in reversed(MAIN)], xlim=(0, 100), xlabel="Errors (%), threshold 0")
        axis.set_title(title, loc="left")
        axis.margins(x=0.15)
    axes[2].set_xlim(0, 112)
    save(figure, "generator_errors")

    figure, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for line, kind in zip(axes, ("SVM", "CNN")):
        models = [m for m in MAIN if m.startswith(kind)]
        edge = max(np.abs(v.scores[m]).max() for m in models)
        bins = np.linspace(-edge, edge, 51)
        for axis, model in zip(line, models):
            for source in SOURCES:
                share = 100 * np.histogram(v.scores[model][v.source == source], bins)[0] / (v.source == source).sum()
                axis.stairs(share, bins, color=COLORS[source][0], alpha=0.12, fill=True)
                axis.stairs(share, bins, color=COLORS[source][0], linewidth=1.6, label=COLORS[source][1])
            axis.axvline(0, color="#191919", linewidth=0.8, linestyle="--")
            axis.set(xlabel="Decision score" if kind == "SVM" else "Logit", ylabel="Clips (%)")
            axis.set_title(f"{LABEL[model]} ({'MMS seen' if dataset_of(model) == 'A' else 'MMS not seen'})", loc="left")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "mms_scores")

    figure, axes = plt.subplots(2, 2, figsize=(7.4, 6.6), layout="constrained")
    for line, d in zip(axes, "AB"):
        for axis, subset in zip(line, ("common", "mms")):
            r = next(r for r in table if (r["model_id"], r["evaluated_on"], r["threshold_policy"]) == (f"CNN_{d}_seed42", subset, "default"))
            grid = np.array([[r["true_human"], r["false_alarm"]], [r["miss"], r["true_synthetic"]]])
            share = grid / grid.sum(axis=1, keepdims=True)
            axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    axis.text(j, i, f"{grid[i, j]}\n{100 * share[i, j]:.1f}%", ha="center", va="center", color="white" if share[i, j] > 0.5 else "#191919")
            axis.set(xticks=[0, 1], xticklabels=["Human", "Synthetic"], yticks=[0, 1], yticklabels=["Human", "Synthetic"], xlabel="Decision (logit threshold 0)", ylabel="True class")
            axis.set_title(f"CNN on {d}, {'common' if subset == 'common' else 'MMS'} validation", loc="left")
            axis.grid(False)
    save(figure, "confusion")

    figure, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for y, model in enumerate(reversed(MAIN)):
        x = [100 * find(model, "mms", p)["error_rate"] for p in POLICIES]
        axis.plot(x, [y, y], color="#c4c4c4", linewidth=2, zorder=1)
        axis.plot(x[0], y, "o", color=STYLE[model[:3]], markersize=9, zorder=2)
        axis.plot(x[1], y, "D", color=STYLE[model[:3]], markerfacecolor="white", markersize=8, zorder=3)
        axis.annotate(f"{x[0]:.0f} / {x[1]:.0f}", (max(x), y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8)
    from matplotlib.lines import Line2D
    figure.legend(handles=[Line2D([], [], linestyle="", marker="o", color="#191919", markersize=8, label="Threshold 0"),
                           Line2D([], [], linestyle="", marker="D", color="#191919", markerfacecolor="white", markersize=7, label="EER threshold frozen on common validation")],
                  loc="outside lower center", ncols=2, fontsize=8)
    axis.set(yticks=range(4), yticklabels=[LABEL[m] for m in reversed(MAIN)], ylim=(-0.5, 3.5), xlim=(-2, 112), xticks=range(0, 101, 20), xlabel="Missed MMS clips out of 100")
    save(figure, "threshold_transfer")


def report():
    v = Validation()
    table, sources, versus, effect, relation = results(v), by_source(v), comparison(v), training_set_effect(v), shortcuts(v)
    for name, content in (("cnn_results", table), ("cnn_generator_results", sources), ("svm_vs_cnn", versus), ("cnn_mms_ablation", effect), ("cnn_shortcut_correlations", relation)):
        write_csv(REPORTS / f"{name}.csv", content)
    draw(v, table, sources, versus)
    for r in table + sources + versus + effect + relation:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("score", "report"))
    {"score": score, "report": report}[parser.parse_args().stage]()
