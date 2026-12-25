"""Figures of the final test. Reads the result tables and stored scores; computes no new decision."""
import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_curve

import analyze_datasets as base
import evaluate_final as final
from data_common import read_csv
from evaluate_final import MAIN, SNR, inventory, subset_index
from final_arms import load_arm

INK, SOFT = "#191919", "#c4c4c4"
COLOR = {"SVM-7": "#4a4a4a", "CNN": "#f47230", "M5": "#00a37a", "M6": "#257de0"}
STYLE = {"SVM-7": ":", "CNN": "--", "M5": "-.", "M6": "-"}
NAME = {"SVM-7": "SVM-7 (classical)", "CNN": "Log-Mel CNN", "M5": "M5 (WavLM MLP)", "M6": "M6 (hybrid MLP)"}
TRAINED = {"clean": "Clean training", "E05": "Clean + distorted training (E05)"}
ARM = {"clean": "Clean", "g711": "G.711 A-law", "gsm": "GSM", "noise": "DEMAND noise", "reverb": "Real rooms"}
MMS = {"A": "MMS (seen in training)", "B": "MMS (unseen)"}


class Tables:
    def __init__(self):
        self.rows = {}
        for r in read_csv(final.REPORTS / "final_results.csv"):
            self.rows[r["trained"], r["model"], r["dataset"], int(r["seed"]), r["arm"], r["subset"], r["threshold_policy"]] = r
        self.compare = read_csv(final.REPORTS / "final_comparisons.csv")
        self.thresholds = {m["model_id"]: m["threshold_frozen_eer"] for m in inventory()}
        self.arms = {}

    def value(self, trained, model, d, arm, subset, field, seed=42, policy="frozen"):
        return float(self.rows[trained, model, d, seed, arm, subset, policy][field])

    def scores(self, trained, model, d, arm, subset, seed=42):
        rows = self.arms.setdefault(arm, load_arm(arm))
        index = subset_index(rows, subset)
        return np.array([rows[i]["label"] for i in index]), np.load(final.SCORES / arm / f"{trained}_{model}_{d}_seed{seed}.npy")[index]


def legend(plt, figure, models=MAIN, marker=None, extra=()):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[m], linestyle="" if marker else STYLE[m], marker=marker, linewidth=2, markersize=8, label=NAME[m]) for m in models]
    figure.legend(handles=[*handles, *extra], loc="outside lower center", ncols=len(handles) + len(extra), fontsize=8)


def curves(t, plt, save):
    """ROC and DET of the four main models. Panels: known generator, two unseen generators, noise."""
    panels = (("A", "clean", "common", "Alania, clean (A)"), ("A", "clean", "xtts", "XTTS-v2, unseen (A)"), ("B", "clean", "mms", "MMS, unseen (B)"), ("A", "noise", "common", "Alania, DEMAND noise (A)"))
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]
    for kind in ("roc", "det"):
        figure, axes = plt.subplots(2, 4, figsize=(12, 6.4), sharex=True, sharey=True)
        for row, trained in zip(axes, TRAINED):
            for axis, (d, arm, subset, title) in zip(row, panels):
                for m in MAIN:
                    y, s = t.scores(trained, m, d, arm, subset)
                    x, hit, _ = roc_curve(y, s, drop_intermediate=False)
                    if kind == "roc":
                        axis.plot(x, hit, color=COLOR[m], linestyle=STYLE[m], linewidth=2, label=f"{m}: AUC {t.value(trained, m, d, arm, subset, 'auc'):.3f}", clip_on=False)
                    else:
                        low = 0.0005
                        axis.plot(norm.ppf(np.clip(x, low, 1 - low)), norm.ppf(np.clip(1 - hit, low, 1 - low)), color=COLOR[m], linestyle=STYLE[m], linewidth=2, label=f"{m}: EER {100 * t.value(trained, m, d, arm, subset, 'eer'):.2f}%")
                axis.set_title(title, loc="left")
                axis.legend(loc="lower right" if kind == "roc" else "upper right", fontsize=7.5, handlelength=2.6)
                if kind == "det":
                    axis.set(xticks=norm.ppf(ticks), yticks=norm.ppf(ticks), xlim=norm.ppf([0.0005, 0.99]), ylim=norm.ppf([0.0005, 0.99]))
                    axis.set_xticklabels([f"{100 * v:g}" for v in ticks], fontsize=7.5)
                    axis.set_yticklabels([f"{100 * v:g}" for v in ticks], fontsize=7.5)
            row[0].set_ylabel(f"{TRAINED[trained]}\n" + ("True positive rate" if kind == "roc" else "Miss rate (%)"))
        for axis in axes[1]:
            axis.set_xlabel("False positive rate" + (" (%)" if kind == "det" else ""))
        save(figure, kind)


def generators(t, plt, save):
    figure, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharey="row")
    for column, d in enumerate("AB"):
        groups = (("common", "Alania\n(seen)"), ("mms", MMS[d].replace(" (", "\n(")), ("xtts", "XTTS-v2\n(unseen)"))
        for row, (field, label, k) in enumerate((("auc", "ROC-AUC", 1), ("fnr", "Missed synthetic clips (%)", 100))):
            axis = axes[row, column]
            for g, (subset, _) in enumerate(groups):
                for shift, trained in ((-0.2, "clean"), (0.2, "E05")):
                    for i, m in enumerate(MAIN):
                        x = g + shift + (i - 1.5) * 0.08
                        low, high = (k * t.value(trained, m, d, "clean", subset, f"{field}_ci_{e}") for e in ("low", "high"))
                        axis.plot([x, x], [low, high], color=SOFT, linewidth=2.5, zorder=1)
                        axis.plot(x, k * t.value(trained, m, d, "clean", subset, field), "o", color=COLOR[m], markerfacecolor=COLOR[m] if trained == "E05" else "white", markeredgewidth=1.8, markersize=7, zorder=2, clip_on=False)
            axis.set(xticks=range(3), xticklabels=[n for _, n in groups], xlim=(-0.5, 2.5))
            axis.grid(axis="x", visible=False)
            if row:
                axis.set_ylim(0, 100)
            if not row:
                axis.set_title(f"Trained on dataset {d}" + (" (with MMS)" if d == "A" else " (without MMS)"), loc="left")
            if not column:
                axis.set_ylabel(label)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], linestyle="", marker="o", color=INK, markerfacecolor=f, markersize=7, label=n) for f, n in (("white", "Clean training"), (INK, "E05 training"))]
    legend(plt, figure, marker="o", extra=extra)
    save(figure, "generators")


def robustness(t, plt, save):
    """Clean against augmented training in every condition: AUC and both error rates at the frozen threshold."""
    from matplotlib.lines import Line2D
    for d in "AB":
        figure, axes = plt.subplots(3, 4, figsize=(12, 7.2), sharey=True, sharex="row")
        for column, m in enumerate(MAIN):
            for row, (field, label, k) in enumerate((("auc", "ROC-AUC", 1), ("fnr", "Missed synthetic clips (%)", 100), ("fpr", "False alarms on real clips (%)", 100))):
                axis = axes[row, column]
                for y, arm in enumerate(ARM):
                    before, after = (k * t.value(x, m, d, arm, "common", field) for x in TRAINED)
                    axis.plot([before, after], [y, y], color=SOFT, linewidth=2.5, zorder=1)
                    axis.plot(before, y, "o", color=COLOR[m], markerfacecolor="white", markeredgewidth=1.8, markersize=8, zorder=2, clip_on=False)
                    axis.plot(after, y, "o", color=COLOR[m], markersize=8, zorder=3, clip_on=False)
                axis.set(yticks=range(5), yticklabels=ARM.values(), ylim=(4.5, -0.5), xlabel=label)
                if row:
                    axis.set_xlim(0, 100)
                else:
                    axis.set_title(NAME[m], loc="left")
        figure.legend(handles=[Line2D([], [], linestyle="", marker="o", color=INK, markerfacecolor=f, markersize=8, label=n) for f, n in (("white", TRAINED["clean"]), (INK, TRAINED["E05"]))], loc="outside lower center", ncols=2, fontsize=8)
        save(figure, f"robustness_{d}")


def snr(t, plt, save):
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for axis, (trained, d) in zip(axes, ((x, d) for x in TRAINED for d in "AB")):
        for m in MAIN:
            axis.plot(SNR, [t.value(trained, m, d, "noise", f"common_snr{s}", "auc") for s in SNR], color=COLOR[m], linestyle=STYLE[m], linewidth=2, marker="o", markersize=6, clip_on=False)
        axis.set(xticks=SNR, xlabel="SNR (dB)")
        axis.set_title(f"{'Clean' if trained == 'clean' else 'E05'} training, dataset {d}", loc="left")
    axes[0].set_ylabel("ROC-AUC (100 + 100 clips per level)")
    legend(plt, figure)
    save(figure, "snr")


def m6_m5(t, plt, save):
    rows = [r for r in t.compare if r["comparison"] == "M6 against M5" and r["seed"] == "42"]
    order = [("g711+gsm+noise", "common", "Mean of three unseen conditions"), ("g711", "common", "G.711 A-law"), ("gsm", "common", "GSM"), ("noise", "common", "DEMAND noise"), ("reverb", "common", "Real rooms"), ("clean", "common", "Clean, Alania"), ("clean", "xtts", "Clean, XTTS-v2 (unseen)"), ("clean", "mms", "Clean, MMS")]
    for field, label, better, name in (("auc", "Difference in ROC-AUC, M6 − M5", "right", "m6_m5_auc"), ("eer", "Difference in EER, M6 − M5 (percentage points)", "left", "m6_m5_eer")):
        k = 100 if field == "eer" else 1
        figure, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True, sharex=True)
        for axis, (trained, d) in zip(axes, ((x, d) for x in ("E05", "clean") for d in "AB")):
            for y, (arm, subset, _) in enumerate(order):
                r = next(r for r in rows if (r["trained"], r["dataset"], r["arm"], r["subset"]) == (trained, d, arm, subset))
                main = r["family"] == "primary"
                axis.plot([k * float(r[f"{field}_ci_low"]), k * float(r[f"{field}_ci_high"])], [y, y], color=COLOR["M6"] if main else "#8a8a8a", linewidth=2.5)
                axis.plot(k * float(r[f"{field}_difference"]), y, "D" if main else "o", color=COLOR["M6"] if main else INK, markersize=8 if main else 6)
            axis.axvline(0, color=INK, linewidth=0.9)
            axis.set(yticks=range(len(order)), yticklabels=[n for *_, n in order], ylim=(len(order) - 0.5, -0.5))
            axis.set_title(f"{'Clean' if trained == 'clean' else 'E05'} training, dataset {d}" + ("\n(diamond: primary comparison)" if (trained, d) == ("E05", "A") and field == "auc" else "\n"), loc="left")
        figure.supxlabel(f"{label}; values to the {better} of 0 favour M6. 95% cluster bootstrap intervals, seed 42", fontsize=9)
        save(figure, name)


def primary(t, plt, save):
    """The primary endpoint on its own scale, next to the other seeds and dataset B."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rows = [r for r in t.compare if r["comparison"] == "M6 against M5" and r["trained"] == "E05" and r["arm"] == "g711+gsm+noise" and r["subset"] == "common"]
    rows.sort(key=lambda r: (r["dataset"], r["seed"]))
    for axis, (field, k, label) in zip(axes, (("auc", 1, "ROC-AUC, M6 − M5 (right of 0 favours M6)"), ("eer", 100, "EER, M6 − M5, percentage points (left of 0 favours M6)"))):
        for y, r in enumerate(rows):
            main = r["family"] == "primary"
            color = COLOR["M6"] if main else INK
            axis.plot([k * float(r[f"{field}_ci_low"]), k * float(r[f"{field}_ci_high"])], [y, y], color=color if main else "#8a8a8a", linewidth=2.5)
            axis.plot(k * float(r[f"{field}_difference"]), y, "D" if main else "o", color=color, markersize=7)
        axis.axvline(0, color=INK, linewidth=0.9)
        axis.set(yticks=range(len(rows)), yticklabels=[f"Dataset {r['dataset']}, seed {r['seed']}" + (" (primary)" if r["family"] == "primary" else "") for r in rows], ylim=(len(rows) - 0.5, -0.5), xlabel=label)
    axes[0].set_title("Mean of G.711, GSM and DEMAND noise; E05 training; 95% intervals", loc="left")
    save(figure, "primary")


def e09b(t, plt, save):
    from matplotlib.lines import Line2D
    rows = read_csv(final.REPORTS / "final_e09b.csv")
    names = {"common_voice": "Common Voice:\nfalse alarms", "alania": "Alania:\nmisses", "xtts": "XTTS-v2:\nmisses"}
    figure, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True, sharex=True)
    for row, trained in zip(axes, TRAINED):
        for axis, m in zip(row, MAIN):
            for y, source in enumerate(names):
                for shift, d in ((-0.17, "A"), (0.17, "B")):
                    r = next(r for r in rows if (r["trained"], r["model"], r["dataset"], r["seed"], r["source"]) == (trained, m, d, "42", source))
                    x = [100 * int(r[f"errors_{w}_frozen"]) / int(r["clips"]) for w in ("before", "after")]
                    axis.plot(x, [y + shift] * 2, color=SOFT, linewidth=2.5, zorder=1)
                    axis.plot(x[0], y + shift, "o", color=COLOR[m], markerfacecolor="white", markeredgewidth=1.8, markersize=7, zorder=2, clip_on=False)
                    axis.plot(x[1], y + shift, "o", color=COLOR[m], markersize=7, zorder=3, clip_on=False)
                    axis.annotate(d, (max(x), y + shift), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5)
            axis.set(yticks=range(3), yticklabels=names.values(), ylim=(2.5, -0.5), xlim=(0, 100))
            axis.set_title(f"{NAME[m]}\n{'clean' if trained == 'clean' else 'E05'} training", loc="left")
    for axis in axes[1]:
        axis.set_xlabel("Errors at the frozen threshold (%)")
    figure.legend(handles=[Line2D([], [], linestyle="", marker="o", color=INK, markerfacecolor=f, markersize=7, label=n) for f, n in (("white", "Main test"), (INK, "Leading silence removed (E09b)"))], loc="outside lower center", ncols=2, fontsize=8)
    save(figure, "e09b")


def confusion(t, plt, save):
    from matplotlib.colors import LinearSegmentedColormap
    shade = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0"])
    for trained in TRAINED:
        panels = (("A", "clean", "common", "Alania, clean"), ("A", "clean", "xtts", "XTTS-v2, unseen"), ("B", "clean", "mms", "MMS, unseen (B)"), ("A", "g711", "common", "G.711"), ("A", "gsm", "common", "GSM"), ("A", "noise", "common", "DEMAND noise"), ("A", "reverb", "common", "Real rooms"))
        figure, axes = plt.subplots(4, 7, figsize=(12, 7), sharex=True, sharey=True)
        for i, m in enumerate(MAIN):
            for j, (d, arm, subset, title) in enumerate(panels):
                n = np.array([[t.value(trained, m, d, arm, subset, f) for f in pair] for pair in (("true_human", "false_alarm"), ("miss", "true_synthetic"))])
                share, axis = n / n.sum(axis=1, keepdims=True), axes[i, j]
                axis.imshow(share, cmap=shade, vmin=0, vmax=1)
                axis.grid(visible=False)
                for a in range(2):
                    for b in range(2):
                        axis.text(b, a, f"{int(n[a, b])}", ha="center", va="center", fontsize=10, color="white" if share[a, b] > 0.6 else INK)
                axis.set(xticks=(0, 1), xticklabels=("human", "synth."), yticks=(0, 1), yticklabels=("human", "synth."))
                if not i:
                    axis.set_title(title, loc="left", fontsize=9)
                if not j:
                    axis.set_ylabel(f"{m}\ntrue class")
        figure.supxlabel(f"Decision at the frozen validation threshold. {TRAINED[trained]}, seed 42; dataset A unless marked B", fontsize=9)
        save(figure, f"confusion_{trained}")


def seeds(t, plt, save):
    from matplotlib.lines import Line2D
    cells = [("clean", "xtts", "XTTS-v2"), ("clean", "mms", "MMS"), ("g711", "common", "G.711"), ("gsm", "common", "GSM"), ("noise", "common", "Noise"), ("reverb", "common", "Real rooms")]
    figure, axes = plt.subplots(1, 4, figsize=(12, 4), sharey=True, sharex=True)
    for axis, (trained, d) in zip(axes, ((x, d) for x in TRAINED for d in "AB")):
        for y, (arm, subset, _) in enumerate(cells):
            for shift, m in ((-0.22, "CNN"), (0, "M5"), (0.22, "M6")):
                x = [100 * t.value(trained, m, d, arm, subset, "fnr", s) for s in final.SEEDS]
                axis.plot([min(x), max(x)], [y + shift] * 2, color=SOFT, linewidth=2.5, zorder=1)
                for v, mark, s in zip(x, "os^", final.SEEDS):
                    axis.plot(v, y + shift, mark, color=COLOR[m], markerfacecolor=COLOR[m] if s == 42 else "white", markersize=6, zorder=3 if s == 42 else 2, clip_on=False)
        axis.set(yticks=range(len(cells)), yticklabels=[n for *_, n in cells], ylim=(len(cells) - 0.5, -0.5), xlim=(0, 100), xlabel="Missed synthetic clips (%)")
        axis.set_title(f"{'Clean' if trained == 'clean' else 'E05'} training, dataset {d}\n(MMS {'seen' if d == 'A' else 'unseen'})", loc="left")
    legend(plt, figure, ("CNN", "M5", "M6"), "o", [Line2D([], [], linestyle="", marker=k, color=INK, markerfacecolor=INK if s == 42 else "white", markersize=6, label=f"Seed {s}") for k, s in zip("os^", final.SEEDS)])
    save(figure, "seeds")


def preparation(t, plt, save):
    """E08: the same controlled clips for models trained on controlled and on raw audio."""
    kinds = (("clean", "clean", "Controlled training,\ncontrolled test"), ("E08M", "clean", "Raw matched training,\ncontrolled test"), ("E08U", "clean", "Raw unmatched training,\ncontrolled test"), ("E08M", "matched_raw", "Raw matched training,\nraw test"), ("E08U", "matched_raw", "Raw unmatched training,\nraw test"))
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, sharex=True)
    for axis, d in zip(axes, "AB"):
        for y, (trained, arm, _) in enumerate(kinds):
            for i, m in enumerate(MAIN):
                at = y + (i - 1.5) * 0.17
                axis.plot([t.value(trained, m, d, arm, "common", f"auc_ci_{e}") for e in ("low", "high")], [at, at], color=SOFT, linewidth=2.5, zorder=1)
                axis.plot(t.value(trained, m, d, arm, "common", "auc"), at, "o", color=COLOR[m], markersize=7, zorder=2, clip_on=False)
        axis.set(yticks=range(len(kinds)), yticklabels=[n for *_, n in kinds], ylim=(len(kinds) - 0.5, -0.5), xlabel="ROC-AUC on the common test clips")
        axis.set_title(f"Dataset {d}", loc="left")
    legend(plt, figure, marker="o")
    save(figure, "e08_preparation")


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    plt, t, done = base.setup_plots(), Tables(), []

    def save(figure, name):
        folder = final.REPORTS / "figures"
        folder.mkdir(exist_ok=True)
        figure.savefig(folder / f"final_{name}.png")
        plt.close(figure)
        done.append(name)

    for draw in (curves, generators, robustness, snr, primary, m6_m5, e09b, confusion, seeds, preparation):
        draw(t, plt, save)
    print(len(done), "figures:", *done)


if __name__ == "__main__":
    main()
