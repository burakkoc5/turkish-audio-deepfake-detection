"""Validation results, paired comparisons, error analysis and figures.

Reads stored scores; trains nothing. Thresholds come from common validation, so results
at that threshold on the same clips are optimistic. Test clips are never loaded.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr
import soundfile as sf

import analyze_datasets as base
from data_common import read_csv, write_csv
from extract_features import SOURCES
from features import load_config as feature_config
from features.filterbanks import triangular_filters
from features.stft import frame_signal, stft
from models import svm
from models.metrics import ClusterBootstrap, at_threshold, auc, equal_error_rate
from svm_data import MANIFESTS, PREDICTIONS, REPORTS, ROOT, SUBSETS, load_rows, pick

FIGURES = ROOT / "reports" / "figures"
NAMES = {"SVM-1": "MFCC static", "SVM-2": "MFCC + deltas", "SVM-3": "LFCC static", "SVM-4": "LFCC + deltas", "SVM-5": "LPC coefficients",
         "SVM-6": "LPC residual", "SVM-7": "All features (main)", "SVM-8": "All, no energy"}
COLORS = {"common_voice": ("#257de0", "Common Voice (human)"), "alania": ("#f47230", "Alania (synthetic)"), "mms": ("#00b894", "MMS-TTS (synthetic)")}
STYLE = {"A": dict(marker="o", color="#191919", markerfacecolor="#191919"), "B": dict(marker="s", color="#191919", markerfacecolor="white")}
MEASURES = {"duration": "after_duration", "rms_dbfs": "after_rms_dbfs", "leading_silence_s": "after_leading_silence_s", "trailing_silence_s": "after_trailing_silence_s",
            "bandwidth_hz": "after_bandwidth_hz", "band_6500_8000_db": "after_band_6500_8000_db"}
FLOORS = ("floor_rate_log_mel_80", "floor_rate_linear_40")


def floor_rates(row):
    """Share of audible frames with at least one filter at the log floor. For the error analysis only."""
    config = feature_config()
    x, rate = sf.read(str(ROOT / row["audio_file"]), dtype="float64")
    s, floor = config["stft"], config["cepstrum"]["log_floor"]
    result = stft(x, rate, s["frame_length"], s["frame_shift"], s["fft_size"])
    audible = (frame_signal(x, s["frame_length"], s["frame_shift"]) ** 2).mean(axis=1) >= config["lpc"]["silent_mean_square"]
    return [float((result.power @ triangular_filters(result.frequencies, n, 0, 8000, scale).T <= floor).any(axis=1)[audible].mean())
            for n, scale in ((80, "mel"), (40, "linear"))]


class Validation:
    def __init__(self):
        rows = load_rows()
        self.rows = [rows[i] for i in pick(rows, "validation")]
        self.labels = np.array([r["label"] for r in self.rows])
        self.source = np.array([r["source"] for r in self.rows])
        role = np.array([r["role"] for r in self.rows])
        self.member = {name: np.isin(role, roles) for name, roles in SUBSETS.items()}
        # MMS has one voice, so each of its clips is its own cluster.
        self.cluster = np.array([r["sample_id"] if r["source"] == "mms" else r["speaker"] for r in self.rows])
        self.scores = dict(np.load(PREDICTIONS / "svm_validation_scores.npz"))
        self.registry = {r["model_id"]: r for r in read_csv(REPORTS / "svm_model_registry.csv")}
        config = svm.load_config()
        self.bootstrap = {name: ClusterBootstrap(self.labels[m], self.cluster[m], config["bootstrap"]["draws"], config["seed"]) for name, m in self.member.items()}

    def threshold(self, model, policy):
        return 0.0 if policy == "default" else float(self.registry[model]["threshold_common_validation_eer"])


def rounded(values, digits=4):
    return {k: round(v, digits) if isinstance(v, float) else v for k, v in values.items()}


def results(v):
    table = []
    for model, r in v.registry.items():
        for subset in ("common", f"own_{r['dataset']}", "mms"):
            m = v.member[subset]
            y, s = v.labels[m], v.scores[model][m]
            low, high = v.bootstrap[subset].interval(s)
            for policy in ("default", "common_validation_eer"):
                table.append({"model_id": model, "trained_on": r["dataset"], "feature_set": r["feature_set"], "features": r["features"],
                              "hyperparameters": "selected" if model.endswith("tuned") else "fixed", "evaluated_on": subset.split("_")[0],
                              "n_human": int((y == 0).sum()), "n_synthetic": int(y.sum()),
                              **rounded({"roc_auc": auc(y, s), "auc_ci_low": low, "auc_ci_high": high, "eer": equal_error_rate(y, s)}, 5),
                              "threshold_policy": policy, "threshold": round(v.threshold(model, policy), 6), **rounded(at_threshold(y, s, v.threshold(model, policy))),
                              **{k: r[k] for k in ("support_vectors", "support_vector_ratio", "train_seconds", "inference_ms_per_clip")}})
    return table


def by_source(v):
    """Error rate of every model on each source; the rate is FPR for human and FNR for synthetic clips."""
    table = []
    for model, r in v.registry.items():
        for source in SOURCES:
            m = v.source == source
            for policy in ("default", "common_validation_eer"):
                wrong = (v.scores[model][m] >= v.threshold(model, policy)) != v.labels[m].astype(bool)
                table.append({"model_id": model, "trained_on": r["dataset"], "feature_set": r["feature_set"], "source": source,
                              "generator_seen_in_training": "" if source == "common_voice" else int(source == "alania" or r["dataset"] == "A"),
                              "error": "false alarm" if source == "common_voice" else "miss", "threshold_policy": policy, "clips": int(m.sum()),
                              "errors": int(wrong.sum()), "error_rate": round(float(wrong.mean()), 4), "median_score": round(float(np.median(v.scores[model][m])), 4)})
    return table


def comparisons(v):
    """Paired AUC differences on the same clips and the same bootstrap draws."""
    pairs = [("E02", f"SVM-3_{d}", f"SVM-1_{d}") for d in "AB"] + [("E02", f"SVM-4_{d}", f"SVM-2_{d}") for d in "AB"]
    pairs += [("deltas", f"SVM-2_{d}", f"SVM-1_{d}") for d in "AB"] + [("deltas", f"SVM-4_{d}", f"SVM-3_{d}") for d in "AB"]
    pairs += [("energy", f"SVM-8_{d}", f"SVM-7_{d}") for d in "AB"] + [("E06", f"{n}_A", f"{n}_B") for n in NAMES]
    table = []
    for topic, first, second in pairs:
        for subset in ("common", "mms"):
            m = v.member[subset]
            a, b = v.scores[first][m], v.scores[second][m]
            low, high = v.bootstrap[subset].interval(a, b)
            table.append({"topic": topic, "first": first, "second": second, "evaluated_on": subset,
                          **rounded({"auc_first": auc(v.labels[m], a), "auc_second": auc(v.labels[m], b), "difference": auc(v.labels[m], a) - auc(v.labels[m], b),
                                     "ci_low": low, "ci_high": high}, 5), "interval_excludes_zero": int(low > 0 or high < 0),
                          **rounded({"eer_first": equal_error_rate(v.labels[m], a), "eer_second": equal_error_rate(v.labels[m], b)})})
    return table


def common_validation(v, table):
    """Fixed models and the stored E01 result on the same 800 clips. E01 is read, not trained again."""
    e01 = {r["trained_on"]: r for r in read_csv(REPORTS / "e01_results.csv")
           if (r["features"], r["preprocessing"], r["evaluated_on"]) == ("E01a audio", "after", "common validation")}
    out = [{"model": "E01 audio-only (logistic regression)", "trained_on": d, "features": 7, **{k: r[k] for k in ("roc_auc", "auc_ci_low", "auc_ci_high", "eer")},
            "auc_minus_e01": 0.0} for d, r in e01.items()]
    for r in table:
        if (r["evaluated_on"], r["threshold_policy"], r["hyperparameters"]) == ("common", "default", "fixed"):
            other = next(q for q in table if (q["model_id"], q["evaluated_on"], q["threshold_policy"]) == (r["model_id"], "common", "common_validation_eer"))
            keep = ("accuracy", "balanced_accuracy", "f1", "fpr", "fnr")
            out.append({"model": f"{r['feature_set']} {NAMES[r['feature_set']]}", **{k: r[k] for k in ("trained_on", "features", "roc_auc", "auc_ci_low", "auc_ci_high", "eer")},
                        "auc_minus_e01": round(r["roc_auc"] - float(e01[r["trained_on"]]["roc_auc"]), 4), **{f"{k}_at_0": r[k] for k in keep},
                        "eer_threshold": other["threshold"], **{f"{k}_at_eer_threshold": other[k] for k in keep}, "support_vectors": r["support_vectors"]})
    return out


def errors(v):
    """Main models at threshold 0: do wrong clips differ from right ones of the same source?"""
    measured = {(r["source"], r["sample_id"]): r for r in read_csv(next(MANIFESTS.glob("processed_full_features_*.csv")))}
    with ProcessPoolExecutor(4) as pool:
        floors = np.array(list(pool.map(floor_rates, v.rows, chunksize=50)))
    values = {n: np.array([float(measured[r["source"], r["sample_id"]][c]) for r in v.rows]) for n, c in MEASURES.items()}
    values.update({n: floors[:, i] for i, n in enumerate(FLOORS)})
    table, listed = [], []
    for dataset in "AB":
        model = f"SVM-7_{dataset}"
        s = v.scores[model]
        wrong = (s >= 0) != v.labels.astype(bool)
        for source in SOURCES:
            m = v.source == source
            counts = {"model_id": model, "source": source, "clips": int(m.sum()), "errors": int((m & wrong).sum()),
                      "high_margin_errors": int((m & wrong & (np.abs(s) > 1)).sum()), "speakers_with_errors": len(set(v.cluster[m & wrong])) if source != "mms" else ""}
            for name, x in values.items():
                rho = spearmanr(x[m], s[m]).statistic if np.ptp(x[m]) else np.nan
                table.append({**counts, "measurement": name, "median_correct": round(float(np.median(x[m & ~wrong])), 4),
                              "median_errors": round(float(np.median(x[m & wrong])), 4) if (m & wrong).any() else "",
                              "error_vs_correct_auc": round(auc(wrong[m], x[m]), 3) if 5 <= (m & wrong).sum() <= m.sum() - 5 else "",
                              "spearman_with_score": round(float(rho), 3)})
        listed += [{"model_id": model, "source": r["source"], "sample_id": r["sample_id"], "score": round(float(s[i]), 4), "high_margin": int(abs(s[i]) > 1),
                    **{n: round(float(x[i]), 4) for n, x in values.items()}} for i, r in enumerate(v.rows) if wrong[i]]
    write_csv(PREDICTIONS / "svm_main_errors.csv", listed)
    return table


def draw(v, table, common, sources, differences):
    plt = base.setup_plots()
    from matplotlib.lines import Line2D
    save = lambda figure, name: (figure.savefig(FIGURES / f"svm_{name}.png"), plt.close(figure))
    row = lambda model, subset: next(r for r in table if (r["model_id"], r["evaluated_on"], r["threshold_policy"]) == (model, subset, "default"))
    order = list(NAMES)[::-1]
    legend = [Line2D([], [], linestyle="", markersize=7, label=f"Trained on {d} ({t})", **STYLE[d]) for d, t in (("A", "Alania + MMS"), ("B", "Alania only"))]

    # ROC: a few feature sets on common validation; the main models on MMS.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    curve = lambda model, subset: base_roc(v.labels[v.member[subset]], v.scores[model][v.member[subset]])
    for name, color in (("SVM-7", "#257de0"), ("SVM-1", "#f47230"), ("SVM-3", "#00b894"), ("SVM-5", "#8a8a8a")):
        axes[0].plot(*curve(f"{name}_A", "common"), color=color, linewidth=2, label=f"{NAMES[name]}, AUC {row(name + '_A', 'common')['roc_auc']:.4f}")
    axes[0].set(xlim=(-0.002, 0.2), ylim=(0.8, 1.002), xlabel="False positive rate (zoomed)", ylabel="True positive rate (zoomed)")
    axes[0].set_title("Common validation, trained on A (400 + 400)", loc="left")
    for d, line, color in (("A", "-", "#257de0"), ("B", "--", "#191919")):
        axes[1].plot(*curve(f"SVM-7_{d}", "mms"), color=color, linestyle=line, linewidth=2, label=f"Trained on {d}, MMS {'seen' if d == 'A' else 'not seen'}, AUC {row(f'SVM-7_{d}', 'mms')['roc_auc']:.3f}")
    axes[1].set(xlim=(-0.01, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set_title("MMS validation, main model (100 + 100)", loc="left")
    for axis in axes:
        axis.legend(loc="lower right", fontsize=8)
    save(figure, "roc")

    # Feature sets: AUC and EER on common validation, both training sets.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for y, name in enumerate(order):
        for d, shift in (("A", 0.15), ("B", -0.15)):
            r = row(f"{name}_{d}", "common")
            axes[0].plot([r["auc_ci_low"], r["auc_ci_high"]], [y + shift] * 2, color="#a8a8a8", linewidth=2, zorder=1)
            axes[0].plot(r["roc_auc"], y + shift, linestyle="", markersize=7, zorder=2, **STYLE[d])
            axes[1].plot(100 * r["eer"], y + shift, linestyle="", markersize=7, clip_on=False, **STYLE[d])
    axes[0].set(yticks=range(8), yticklabels=[f"{NAMES[n]} ({row(n + '_A', 'common')['features']})" for n in order], xlabel="ROC-AUC (95% interval)")
    axes[1].set(xlabel="Equal error rate (%)", xlim=(0, None))
    axes[0].set_title("Common validation (400 + 400)", loc="left")
    axes[1].legend(handles=legend, loc="upper right", fontsize=8)
    save(figure, "feature_sets")

    # E02 differences.
    figure, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    labels = {("SVM-3", "SVM-1"): "LFCC minus MFCC, static", ("SVM-4", "SVM-2"): "LFCC minus MFCC, with deltas", ("SVM-2", "SVM-1"): "Deltas added to MFCC", ("SVM-4", "SVM-3"): "Deltas added to LFCC"}
    for y, (pair, label) in enumerate(reversed(labels.items())):
        for d, shift in (("A", 0.13), ("B", -0.13)):
            r = next(r for r in differences if (r["first"], r["second"], r["evaluated_on"]) == (f"{pair[0]}_{d}", f"{pair[1]}_{d}", "common"))
            axis.plot([r["ci_low"], r["ci_high"]], [y + shift] * 2, color="#a8a8a8", linewidth=2, zorder=1)
            axis.plot(r["difference"], y + shift, linestyle="", markersize=7, zorder=2, **STYLE[d])
    axis.axvline(0, color="#191919", linewidth=0.8, linestyle="--")
    axis.set(yticks=range(4), yticklabels=list(labels.values())[::-1], xlabel="ROC-AUC difference on common validation (paired 95% interval)")
    figure.legend(handles=legend, loc="outside lower center", ncols=2, fontsize=8)
    save(figure, "mfcc_lfcc")

    # Confusion matrices of the main models.
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 6.6), layout="constrained")
    for line, d in zip(axes, "AB"):
        for axis, subset, title in zip(line, ("common", "mms"), ("common validation", "MMS validation")):
            r = row(f"SVM-7_{d}", subset)
            grid = np.array([[r["true_human"], r["false_alarm"]], [r["miss"], r["true_synthetic"]]])
            share = grid / grid.sum(axis=1, keepdims=True)
            axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    axis.text(j, i, f"{grid[i, j]}\n{100 * share[i, j]:.1f}%", ha="center", va="center", color="white" if share[i, j] > 0.5 else "#191919")
            axis.set(xticks=[0, 1], xticklabels=["Human", "Synthetic"], yticks=[0, 1], yticklabels=["Human", "Synthetic"], xlabel="Decision (threshold 0)", ylabel="True class")
            axis.set_title(f"Trained on {d}, {title}", loc="left")
            axis.grid(False)
    save(figure, "confusion")

    # MMS misses.
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for y, name in enumerate(order):
        x = {d: 100 * next(r["error_rate"] for r in sources if (r["model_id"], r["source"], r["threshold_policy"]) == (f"{name}_{d}", "mms", "default")) for d in "AB"}
        axis.plot([x["A"], x["B"]], [y, y], color="#c4c4c4", linewidth=2, zorder=1)
        for d in "AB":
            axis.plot(x[d], y, linestyle="", markersize=8, zorder=2, clip_on=False, **STYLE[d])
            axis.annotate(f"{x[d]:.0f}", (x[d], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axis.set(yticks=range(8), yticklabels=[NAMES[n] for n in order], xlabel="Missed MMS clips out of 100 (threshold 0)", xlim=(-1, 104), ylim=(-0.5, 7.6))
    figure.legend(handles=[Line2D([], [], linestyle="", markersize=7, label=f"Trained on {d}: MMS {t}", **STYLE[d]) for d, t in (("A", "voice seen"), ("B", "never seen"))],
                  loc="outside lower center", ncols=2, fontsize=8)
    save(figure, "mms_misses")

    # Score distributions of the main models.
    figure, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, layout="constrained")
    edge = max(np.abs(v.scores[f"SVM-7_{d}"]).max() for d in "AB")
    bins = np.linspace(-edge, edge, 61)
    for axis, d in zip(axes, "AB"):
        for source in SOURCES:
            s = v.scores[f"SVM-7_{d}"][v.source == source]
            share = 100 * np.histogram(s, bins)[0] / len(s)
            axis.stairs(share, bins, color=COLORS[source][0], alpha=0.12, fill=True)
            axis.stairs(share, bins, color=COLORS[source][0], linewidth=1.6, label=f"{COLORS[source][1]}, n = {len(s)}")
        axis.axvline(0, color="#191919", linewidth=0.8, linestyle="--")
        axis.set_ylabel("Clips (%)")
        axis.set_title(f"Main model trained on {d} ({'Alania + MMS' if d == 'A' else 'Alania only'})", loc="left")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].set_xlabel("SVM decision score (dashed: threshold 0; not a probability)")
    save(figure, "scores")

    # E01 against the SVMs.
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    models = list(dict.fromkeys(r["model"] for r in common))[::-1]
    for y, name in enumerate(models):
        for d, shift in (("A", 0.15), ("B", -0.15)):
            r = next(r for r in common if (r["model"], r["trained_on"]) == (name, d))
            axis.plot([float(r["auc_ci_low"]), float(r["auc_ci_high"])], [y + shift] * 2, color="#a8a8a8", linewidth=2, zorder=1)
            axis.plot(float(r["roc_auc"]), y + shift, linestyle="", markersize=7, zorder=2, **STYLE[d])
    axis.set(yticks=range(len(models)), yticklabels=["E01: 7 recording measures" if m.startswith("E01") else NAMES[m.split()[0]] for m in models], xlabel="ROC-AUC on common validation (95% interval)")
    axis.legend(handles=legend, loc="lower left", fontsize=8)
    save(figure, "e01_comparison")

    # Sensitivity.
    grid = read_csv(REPORTS / "svm_hyperparameters.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    cs, gs = sorted({float(r["C"]) for r in grid}), sorted({float(r["gamma_times_d"]) for r in grid})
    for axis, d in zip(axes, "AB"):
        cell = {(float(r["C"]), float(r["gamma_times_d"])): float(r["common_auc"]) for r in grid if r["dataset"] == d}
        image = np.array([[cell[c, g] for g in gs] for c in cs])
        mesh = axis.imshow(image, cmap="Blues", vmin=min(float(r["common_auc"]) for r in grid), vmax=1, origin="lower")
        for i in range(3):
            for j in range(3):
                axis.text(j, i, f"{image[i, j]:.5f}", ha="center", va="center", fontsize=8, color="white" if image[i, j] > 0.96 else "#191919")
        axis.set(xticks=range(3), xticklabels=[f"{g:g}/d" for g in gs], yticks=range(3), yticklabels=[f"{c:g}" for c in cs], xlabel="gamma", ylabel="C")
        axis.set_title(f"Trained on {d}", loc="left")
        axis.grid(False)
    figure.colorbar(mesh, ax=axes, label="ROC-AUC, common validation")
    save(figure, "sensitivity")


def base_roc(labels, scores):
    from sklearn.metrics import roc_curve
    return roc_curve(labels, scores)[:2]


def main():
    v = Validation()
    table, sources, differences, analysis = results(v), by_source(v), comparisons(v), errors(v)
    common = common_validation(v, table)
    for name, content in (("svm_results", table), ("svm_generator_results", sources), ("svm_comparisons", differences), ("svm_common_validation", common), ("svm_error_analysis", analysis)):
        write_csv(REPORTS / f"{name}.csv", content)
    ids = [{"sample_id": r["sample_id"], "source": r["source"], **{m: round(float(s[i]), 6) for m, s in v.scores.items()}} for i, r in enumerate(v.rows)]
    write_csv(PREDICTIONS / "svm_validation_scores.csv", ids)
    draw(v, table, common, sources, differences)
    for r in differences + common + analysis:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()
