"""Exploratory figures of the WavLM embeddings. Training clips only.

PCA is for viewing. It is fitted on centred, unscaled values, is not stored, and must not
be used to choose a layer.
"""
import numpy as np

import analyze_datasets as base
from extract_wavlm import REPORTS, ROOT, SOURCES, cache_folder, load_rows
from data_common import write_csv
from features import wavlm

FIGURES = ROOT / "reports" / "figures"
COLORS = {"common_voice": ("#257de0", "Common Voice (human)"), "alania": ("#f47230", "Alania (synthetic)"), "mms": ("#00b894", "MMS-TTS (synthetic)")}
CLASSES = {"human": ("#257de0", "Human"), "synthetic": ("#8a5a00", "Synthetic")}


def main():
    config, rows = wavlm.load_config(), load_rows()
    train = np.array([r["split"] == "train" for r in rows])
    store = np.load(cache_folder(config) / "embeddings.npy")[train].astype(np.float64)
    source, layers = np.array([r["source"] for r in rows])[train], config["layers"]
    label = np.where(source == "common_voice", "human", "synthetic")
    plt = base.setup_plots()
    save = lambda figure, name: (figure.savefig(FIGURES / f"wavlm_{name}.png"), plt.close(figure))

    figure, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for k, (axis, layer) in enumerate(zip(axes.flat, layers)):
        norm = np.linalg.norm(store[:, k], axis=1)
        bins = np.linspace(norm.min(), norm.max(), 61)
        for s in SOURCES:
            share = 100 * np.histogram(norm[source == s], bins)[0] / (source == s).sum()
            axis.stairs(share, bins, color=COLORS[s][0], alpha=0.12, fill=True)
            axis.stairs(share, bins, color=COLORS[s][0], linewidth=1.6, label=COLORS[s][1])
        axis.set(xlabel="L2 norm of the 1536-value embedding", ylabel="Clips (%)")
        axis.set_title(f"Layer {layer}", loc="left")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "norms")

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, part, title in zip(axes, (slice(0, 768), slice(768, None)), ("Temporal mean, 768 values", "Temporal standard deviation, 768 values")):
        for s in SOURCES:
            axis.plot(range(len(layers)), [store[source == s, k, part].var(axis=0).sum() for k in range(len(layers))], color=COLORS[s][0], linewidth=2, marker="o", label=COLORS[s][1])
        axis.set(xticks=range(len(layers)), xticklabels=layers, xlabel="Transformer layer", ylabel="Total variance across clips")
        axis.set_ylim(bottom=0)
        axis.set_title(title, loc="left")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "layer_variance")

    table, points = [], []
    for k, layer in enumerate(layers):
        x = store[:, k] - store[:, k].mean(axis=0)
        values, vectors = np.linalg.eigh(x.T @ x / len(x))
        share = np.cumsum(values[::-1]) / values.sum()
        points.append((x @ vectors[:, ::-1][:, :2], share))
        table.append({"layer": layer, "clips": len(x), "pc1_share": round(share[0], 4), "pc2_share": round(share[1] - share[0], 4),
                      **{f"components_for_{int(100 * p)}": int(np.searchsorted(share, p)) + 1 for p in (0.5, 0.9, 0.95, 0.99)}})
        print(*table[-1].values(), sep=" | ")
    write_csv(REPORTS / "wavlm_pca.csv", table)

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for (_, share), layer, color in zip(points, layers, ("#9cc3f0", "#5b9be6", "#257de0", "#0f3f7a")):
        axis.plot(range(1, 201), 100 * share[:200], color=color, linewidth=2, label=f"Layer {layer}")
    axis.set(xlabel="Principal components", ylabel="Cumulative variance (%)", xlim=(1, 200), ylim=(0, 100))
    axis.legend(loc="lower right", fontsize=8)
    save(figure, "pca_variance")

    figure, axes = plt.subplots(2, len(layers), figsize=(14, 7.2), layout="constrained")
    order = np.random.default_rng(42).permutation(len(store))  # No group is always drawn on top.
    for line, groups, colours in zip(axes, (source, label), (COLORS, CLASSES)):
        for axis, (xy, share), layer in zip(line, points, layers):
            axis.scatter(*xy[order].T, s=3, alpha=0.35, linewidths=0, c=[colours[g][0] for g in groups[order]], rasterized=True)
            axis.set(xlabel=f"PC1 ({100 * share[0]:.0f}%)", ylabel=f"PC2 ({100 * (share[1] - share[0]):.0f}%)")
            axis.set_title(f"Layer {layer}, by {'source' if colours is COLORS else 'class'}", loc="left")
        handles = [plt.Line2D([], [], linestyle="", marker="o", color=c, label=name) for c, name in colours.values()]
        line[0].legend(handles=handles, fontsize=7, loc="best")
    save(figure, "pca_scatter")


if __name__ == "__main__":
    main()
