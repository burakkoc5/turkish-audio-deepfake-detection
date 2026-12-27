"""Draw the three figures of the report as vector PDF (and PNG copies in results/figures).

Figures 2 and 3 read final_results.csv and final_comparisons.csv in results/tables. Figure 1 is a diagram.
Run from any folder:  python scripts/make_paper_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from paper_data import MODELS, REPORT, ROOT, m6_m5, result

INK, SOFT, GRID = "#191919", "#6b6b6b", "#dddddd"
COLOR = {"SVM-7": "#4a4a4a", "CNN": "#f47230", "M5": "#00a37a", "M6": "#257de0"}
MARK = {"SVM-7": "s", "CNN": "^", "M5": "o", "M6": "D"}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "xtick.major.size": 2.5})


def save(figure, name):
    figure.savefig(REPORT / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(ROOT / "results" / "figures" / f"paper_{name}.png", dpi=300)
    plt.close(figure)


def pipeline():
    figure = plt.figure(figsize=(7.16, 1.74))
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 7.16), ylim=(0.08, 1.82))
    ax.axis("off")

    def box(x, y, w, h, title, text="", face="white", edge=INK, width=0.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", facecolor=face, edgecolor=edge, linewidth=width))
        lines = text.count("\n") + 1 if text else 0
        if text:
            ax.text(x + w / 2, y + h / 2 + 0.058 * lines, title, ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(x + w / 2, y + h / 2 - 0.062, text, ha="center", va="center", fontsize=7.2, linespacing=1.08)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8, fontweight="bold")

    def arrow(points, color=INK, width=0.8):
        xs, ys = zip(*points)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, linewidth=width, solid_joinstyle="miter", zorder=0)
        ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": width, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})

    classical, learned, plain = "#fdeee6", "#e2f4ef", "#f2f2f2"
    top, mid, low = 1.56, 0.97, 0.38           # Centre lines of the three feature paths.
    box(0.05, mid - 0.31, 0.95, 0.62, "Audio input", "genuine or\nsynthetic speech", plain)
    box(1.20, mid - 0.41, 1.13, 0.82, "Preprocessing", "mono, 16 kHz\nedges $\\leq$ 0.1 s\nactive level\n$-$20 dBFS", plain)
    box(2.62, mid - 0.23, 1.30, 0.46, "Cepstra and LPC", "own MFCC, LFCC, LPC", classical)
    box(2.62, top - 0.21, 1.30, 0.42, "Log-Mel spectrogram", "own STFT, 80 bands", classical)
    box(2.62, low - 0.23, 1.30, 0.46, "Frozen WavLM", "Transformer layer 3", learned)
    box(4.14, mid - 0.23, 0.98, 0.46, "Mean + SD", "282 values", classical)
    box(4.14, low - 0.23, 0.98, 0.46, "Mean + SD", "1,536 values", learned)
    right, w = 5.62, 1.49
    box(right, top - 0.18, w, 0.36, "CNN", "neural baseline", edge=COLOR["CNN"], width=1.2)
    box(right, 1.03, w, 0.32, "SVM-7", "classical baseline", edge=COLOR["SVM-7"], width=1.2)
    box(right, 0.56, w, 0.42, "M6: fusion + MLP", "282 + 1,536 = 1,818", edge=COLOR["M6"], width=2.0)
    box(right, 0.12, w, 0.38, "M5: WavLM + MLP", "same MLP, 1,536 only", edge=COLOR["M5"], width=1.2)

    arrow([(1.00, mid), (1.20, mid)])
    arrow([(2.33, mid), (2.62, mid)])
    arrow([(2.475, mid), (2.475, top), (2.62, top)])
    arrow([(2.475, mid), (2.475, low), (2.62, low)])
    arrow([(3.92, mid), (4.14, mid)])
    arrow([(3.92, low), (4.14, low)])
    arrow([(3.92, top), (right, top)])
    arrow([(5.12, 1.08), (5.40, 1.08), (5.40, 1.19), (right, 1.19)])
    arrow([(5.12, 0.88), (right, 0.88)], COLOR["M6"], 1.4)
    arrow([(5.12, 0.48), (5.36, 0.48), (5.36, 0.69), (right, 0.69)], COLOR["M6"], 1.4)
    arrow([(5.12, 0.28), (right, 0.28)], COLOR["M5"], 1.4)
    for y, title, text in ((1.69, "Training augmentation", "MP3, Opus, noise, simulated rooms"),
                           (0.23, "Final test only", "XTTS-v2, G.711, GSM, DEMAND, measured rooms")):
        ax.text(0.05, y + 0.065, title, fontsize=7.6, fontweight="bold", va="center")
        ax.text(0.05, y - 0.065, text, fontsize=7.2, va="center")
    save(figure, "fig1_pipeline")


CONDITIONS = (("Known generator", "clean", "common"), ("XTTS-v2", "clean", "xtts"), ("G.711 A-law", "g711", "common"),
              ("GSM 06.10", "gsm", "common"), ("DEMAND noise", "noise", "common"), ("Measured rooms", "reverb", "common"))


def threshold():
    figure, (left, right) = plt.subplots(1, 2, figsize=(3.5, 2.10), sharey=True)
    figure.subplots_adjust(left=0.285, right=0.965, top=0.885, bottom=0.195, wspace=0.13)
    for axis in (left, right):
        axis.axhspan(3 - 0.5, 3 + 0.5, color="#eeeeee", linewidth=0, zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", color=GRID, linewidth=0.5)
        axis.set_axisbelow(True)
    for i, (_, arm, subset) in enumerate(CONDITIONS):
        for j, model in enumerate(MODELS):
            cell, y = result(model, arm, subset), i + (j - 1.5) * 0.2
            style = {"color": COLOR[model], "marker": MARK[model], "markersize": 4.3, "markeredgecolor": "white", "markeredgewidth": 0.4, "linestyle": "", "clip_on": False, "zorder": 3}
            left.plot(float(cell["auc"]), y, **style)
            miss = 100 * float(cell["fnr"])
            right.plot([0, miss], [y, y], color=COLOR[model], linewidth=1.1, zorder=2)
            right.plot(miss, y, **style)
    left.set(xlim=(0.5, 1.0), xticks=(0.5, 0.75, 1.0), yticks=range(len(CONDITIONS)), yticklabels=[c[0] for c in CONDITIONS], ylim=(5.55, -0.55))
    right.set(xlim=(0, 100), xticks=(0, 50, 100))
    left.set_xlabel("ROC-AUC")
    right.set_xlabel("Missed clips (%)")
    left.set_xticklabels(["0.5", "0.75", "1"])
    for axis in (left, right):
        axis.tick_params(labelsize=9)
        axis.xaxis.label.set_size(9)
    m5 = result("M5", "gsm")
    left.annotate(f"M5: {float(m5['auc']):.4f}", (float(m5["auc"]), 3.1), xytext=(0.94, 3.12), ha="right", va="center", fontsize=8.5)
    right.annotate(f"M5: {100 * float(m5['fnr']):.2f}%", (100 * float(m5["fnr"]), 3.1), xytext=(47, 3.29), ha="left", va="center", fontsize=8.5)
    figure.legend(handles=[Line2D([], [], linestyle="", marker=MARK[m], color=COLOR[m], markersize=5.6, label=m) for m in MODELS],
                  loc="upper center", ncols=4, fontsize=9, frameon=False, handletextpad=0.1, columnspacing=1.4, bbox_to_anchor=(0.55, 1.0), borderaxespad=0.2)
    save(figure, "fig2_threshold")


def forest():
    pooled = "g711+gsm+noise"
    entries = [("Primary (mean)", m6_m5(pooled), "primary", 0.0),
               ("G.711 A-law", m6_m5("g711"), "secondary", 1.5), ("GSM 06.10", m6_m5("gsm"), "secondary", 2.4),
               ("DEMAND noise", m6_m5("noise"), "secondary", 3.3), ("Measured rooms", m6_m5("reverb"), "secondary", 4.2)]
    entries += [(f"Set {d}, seed {s}", m6_m5(pooled, d, s), "exploratory", 5.7 + 0.9 * i)
                for i, (d, s) in enumerate((("A", 43), ("A", 44), ("B", 42), ("B", 43), ("B", 44)))]
    figure, axis = plt.subplots(figsize=(3.5, 1.72))
    figure.subplots_adjust(left=0.31, right=0.98, top=0.985, bottom=0.24)
    axis.axhspan(-0.62, 0.62, color="#e6effb", linewidth=0)
    axis.axvline(0, color=INK, linewidth=0.8)
    look = {"primary": (COLOR["M6"], COLOR["M6"], 4.8, 1.6), "secondary": (INK, INK, 4.5, 1.1), "exploratory": (SOFT, "white", 4.2, 0.9)}
    for _, r, kind, y in entries:
        color, face, size, width = look[kind]
        axis.plot([1000 * float(r["auc_ci_low"]), 1000 * float(r["auc_ci_high"])], [y, y], color=color, linewidth=width, solid_capstyle="butt")
        axis.plot(1000 * float(r["auc_difference"]), y, marker="D", markersize=size, color=color, markerfacecolor=face, markeredgewidth=0.9)
    for y, text in ((0.0, "primary"), (1.5, "secondary (Holm)"), (5.7, "exploratory")):
        axis.text(18.6, y, text, ha="right", va="center", fontsize=8.5, style="italic", color=INK if y else COLOR["M6"])
    for y, r in ((0.0, entries[0][1]), (3.38, entries[4][1])):
        d, low, high = (1000 * float(r[c]) for c in ("auc_difference", "auc_ci_low", "auc_ci_high"))
        axis.text(0.9 if y == 0 else 11.4, y, f"{d:+.2f} [{low:+.2f}, {high:+.2f}]".replace("-", "\u2212"), ha="left" if y == 0 else "center", va="center", fontsize=8.5)
    axis.set(ylim=(10.0, -0.75), xlim=(-6, 19), yticks=[e[3] for e in entries], yticklabels=[e[0] for e in entries], xticks=(-5, 0, 5, 10, 15))
    axis.get_yticklabels()[0].set_fontweight("bold")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", color=GRID, linewidth=0.5)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=8.5)
    axis.set_xlabel(r"AUC(M6) $-$ AUC(M5), in units of $10^{-3}$", fontsize=9)
    save(figure, "fig3_m6_m5")


if __name__ == "__main__":
    pipeline()
    threshold()
    forest()
