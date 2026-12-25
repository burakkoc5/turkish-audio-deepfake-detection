"""Draw the final-test figures again from the published tables, without audio, models or scores.

The ROC and DET curves are left out: they need one score per recording, and these scores are not published.
Run from any folder:  python scripts/plot_results.py --output build/figures
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import analyze_datasets  # noqa: E402
import evaluate_final  # noqa: E402
import plot_final  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "figures", help="folder for the PNG files (default: build/figures)")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    evaluate_final.REPORTS = ROOT / "results" / "tables"
    plot_final.inventory = lambda: []  # The model files are not needed for tables.
    plt, tables, done = analyze_datasets.setup_plots(), plot_final.Tables(), []

    def save(figure, name):
        figure.savefig(output / f"final_{name}.png")
        plt.close(figure)
        done.append(name)

    for draw in (plot_final.generators, plot_final.robustness, plot_final.snr, plot_final.primary, plot_final.m6_m5,
                 plot_final.e09b, plot_final.confusion, plot_final.seeds, plot_final.preparation):
        draw(tables, plt, save)
    print(len(done), "figures in", output)


if __name__ == "__main__":
    main()
