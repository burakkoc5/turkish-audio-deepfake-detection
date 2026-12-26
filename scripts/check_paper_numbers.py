"""Compare the numbers written in the report text with the published tables and settings.

Every entry holds a text fragment that must occur in the report and the values that must occur in it.
The values are recomputed here from the source, with half-up rounding.
Run from any folder:  python scripts/check_paper_numbers.py
"""
import csv
import re
from decimal import ROUND_HALF_UP, Decimal

import yaml

from paper_data import MODELS, REPORT, ROOT, m6_m5, one, result, rows, table

CONFIG = ROOT / "configs"
TEXT = " ".join(" ".join(p.read_text(encoding="utf-8").split()) for p in sorted((REPORT / "sections").glob("*.tex")))
TEXT = TEXT.replace("~", " ").replace("{,}", ",")
failures, checked = [], 0


def fmt(value, digits, sign=False):
    d = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{d:+}" if sign else f"{d}"


def check(fragment, *values):
    """The fragment must be in the text and contain every value as a complete number."""
    global checked
    fragment = fragment.replace("~", " ")
    if fragment not in TEXT:
        failures.append(f"not in the text: {fragment}")
    for value in values:
        checked += 1
        if not re.search(rf"(?<![\d.]){re.escape(str(value))}(?!\.?\d)", fragment):
            failures.append(f"{value} missing in: {fragment}")


def load(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def span(cells, field, digits):
    v = [float(c[field]) for c in cells]
    return fmt(min(v), digits), fmt(max(v), digits)


# Abstract and results: primary comparison.
p = one("final_primary.csv")
check("AUC is 0.997546 for M6 and 0.998367 for M5", fmt(p["auc_left"], 6), fmt(p["auc_right"], 6))
check(r"$\delta=-0.000821$, 95\% CI $[-0.001831,+0.000046]$, $p=0.064$", fmt(p["auc_difference"], 6), fmt(p["auc_ci_low"], 6), fmt(p["auc_ci_high"], 6), fmt(p["auc_p"], 3))
check(r"difference $-0.0008$, 95\% CI $[-0.0018, +0.00005]$", fmt(p["auc_difference"], 4), fmt(p["auc_ci_low"], 4), fmt(p["auc_ci_high"], 5))
check(r"2.33\% against 1.83\%, a difference of $+0.50$ percentage points $[-0.33,+1.31]$",
      *(fmt(100 * float(p[c]), 2) for c in ("eer_left", "eer_right", "eer_difference", "eer_ci_low", "eer_ci_high")))
assert p["supported"].lower() in ("0", "false")
runs = [m6_m5("g711+gsm+noise", d, s) for d in "AB" for s in (42, 43, 44)]
assert all(float(r["auc_difference"]) < 0 for r in runs)
check("favors M5 in all six runs")

# Secondary comparison.
r = m6_m5("reverb")
check(r"0.996944 against 0.986006, a gain of $+0.010938$ $[0.005188, 0.017740]$ with Holm-adjusted $p=0.0008$",
      *(fmt(r[c], 6) for c in ("auc_left", "auc_right", "auc_difference", "auc_ci_low", "auc_ci_high")), fmt(r["auc_p_holm"], 4))
assert all(float(m6_m5("reverb", d, s)["auc_difference"]) > 0 for d in "AB" for s in (42, 43, 44))
assert all(float(m6_m5(a)["auc_p_holm"]) > 0.05 for a in ("g711", "gsm", "noise"))

# Threshold transfer under GSM.
g = result("M5", "gsm")
check("AUC of 0.997787 and an EER of 2.25", fmt(g["auc"], 6), fmt(100 * float(g["eer"]), 2))
check(r"misses 157 of 400 synthetic clips (39.25\%) with no false alarm: accuracy is 80.375\%, recall 60.75\% and F1 0.756",
      g["miss"], g["synthetic_clips"], fmt(100 * float(g["fnr"]), 2), fmt(100 * float(g["accuracy"]), 3), fmt(100 * float(g["recall"]), 2), fmt(g["f1"], 3))
assert g["false_alarm"] == "0"
check("M5 still has an AUC of 0.998 but misses 157 of 400", fmt(g["auc"], 3), g["miss"])
check("M6 misses 159 and the CNN 346", result("M6", "gsm")["miss"], result("CNN", "gsm")["miss"])
seeds = {m: sorted(int(result(m, "gsm", seed=s)["miss"]) for s in (42, 43, 44)) for m in ("M5", "M6", "CNN")}
check("138--158 for M5, 159--266 for M6 and 53--346 for the CNN", *(x for m in ("M5", "M6", "CNN") for x in (seeds[m][0], seeds[m][2])))
check("M5 misses 182 and M6 386", result("M5", "gsm", dataset="B")["miss"], result("M6", "gsm", dataset="B")["miss"])

# Known and unseen generators.
grid = [(m, t, d) for m in MODELS for t in ("clean", "E05") for d in "AB"]
known = [result(m, "clean", "common", t, d) for m, t, d in grid]
assert min(float(c["auc"]) for c in known) >= 0.9998
check("at least 0.9998, with at most 2 misses and 5 false alarms", max(int(c["miss"]) for c in known), max(int(c["false_alarm"]) for c in known))
xtts = [result(m, "clean", "xtts", t, d) for m, t, d in grid]
check("between 0.9896 and 0.9993", *span(xtts, "auc", 4))
check("17 to 84 of 400 XTTS clips", min(int(c["miss"]) for c in xtts), max(int(c["miss"]) for c in xtts))
s3 = [r for r in table("final_comparisons.csv") if r["family"] == "S3"]
assert len(s3) == 8
check(r"($-0.0088$ to $-0.0007$, adjusted $p\le0.0016$)", *span(s3, "auc_difference", 4), fmt(max(float(r["auc_p_holm"]) for r in s3), 4))
for t in ("clean", "E05"):
    assert max(MODELS, key=lambda m: float(result(m, "clean", "xtts", t)["auc"])) == "M6"
c = result("CNN", "clean", "xtts", "clean")
check(r"AUC of 0.998 and still misses 21\%", fmt(c["auc"], 3), fmt(100 * float(c["fnr"]), 0))
check("SVM-7 misses 92 of 100 MMS clips", result("SVM-7", "clean", "mms", "clean", "B")["miss"])
assert result("SVM-7", "clean", "mms", "clean", "A")["miss"] == "0"
mms = [int(result(m, "clean", "mms", t, "B")["miss"]) for m in ("M5", "M6") for t in ("clean", "E05")]
mms_all = [int(result(m, "clean", "mms", t, "B", s)["miss"]) for m in ("M5", "M6") for t in ("clean", "E05") for s in (42, 43, 44)]
check("4 to 8 with seed 42 and 2 to 21 over three seeds", min(mms), max(mms), min(mms_all), max(mms_all))

# Unseen generator and unseen channel together: MMS clips under GSM, models trained on set B.
both = {(m, s): result(m, "gsm", "mms", "E05", "B", s) for m in ("M5", "M6") for s in (42, 43, 44)}
dry = {m: result(m, "clean", "mms", "E05", "B")["miss"] for m in ("M5", "M6")}
check("M5 misses 98 of 100 clips (clean: 8) and M6 all 100 (clean: 7), at AUCs of 0.9875 and 0.9441",
      both["M5", 42]["miss"], both["M5", 42]["synthetic_clips"], dry["M5"], both["M6", 42]["miss"], dry["M6"], fmt(both["M5", 42]["auc"], 4), fmt(both["M6", 42]["auc"], 4))
check("Seeds 43 and 44 give 96 and 98 misses for M5, 99 and 100 for M6", *(both[m, s]["miss"] for m in ("M5", "M6") for s in (43, 44)))
check("miss 54 (M5) and 66 (M6) with seed 42", *(result(m, "gsm", "mms")["miss"] for m in ("M5", "M6")))
assert min(float(r["auc"]) for r in both.values()) > 0.94
check("with an AUC still above 0.94")

# Second fixed threshold rule (zero) for the central GSM result.
zero = [r for r in table("final_results.csv") if (r["model"], r["trained"], r["dataset"], r["seed"], r["arm"], r["subset"], r["threshold_policy"]) == ("M5", "E05", "A", "42", "gsm", "common", "natural")]
assert len(zero) == 1 and float(zero[0]["threshold"]) == 0 and zero[0]["auc"] == g["auc"]
check(r"still misses 117 of 400 clips (29.25\%) at the same AUC", zero[0]["miss"], zero[0]["synthetic_clips"], fmt(100 * float(zero[0]["fnr"]), 2))

# Channels.
svm = [result("SVM-7", a, "common", t, d) for a in ("g711", "gsm") for t in ("clean", "E05") for d in "AB"]
check("(AUC 0.55--0.62 over both sets)", *span(svm, "auc", 2))
assert all(result("SVM-7", a, "common", t)["miss"] == "400" for a in ("g711", "gsm") for t in ("clean", "E05"))
check("misses 399 and 400 of 400", result("M4", "g711", trained="clean")["miss"], result("M4", "gsm", trained="clean")["miss"])
s2 = {r["model"]: r for r in table("final_comparisons.csv") if r["family"] == "S2"}
check(r"by 0.0048 (M5) to 0.0462 (SVM-7), with adjusted $p\le0.0008$", fmt(s2["M5"]["auc_difference"], 4), fmt(s2["SVM-7"]["auc_difference"], 4), fmt(max(float(r["auc_p_holm"]) for r in s2.values()), 4))
check("falls from 0.99997 to 0.9978", fmt(result("M5", "gsm", trained="clean")["auc"], 5), fmt(g["auc"], 4))
assert float(result("M5", "g711")["auc"]) < float(result("M5", "g711", trained="clean")["auc"])  # The gain comes from noise only.
check("from 56 to 153 for SVM-7 and from 40 to 173 for the CNN", *(result(m, "noise", trained=t)["false_alarm"] for m in ("SVM-7", "CNN") for t in ("clean", "E05")))

# Shortcut experiments.
e01 = lambda pre, sub, feat="E01a": [r for r in table("final_e01.csv") if (r["preprocessing"], r["subset"], r["features"]) == (pre, sub, feat) and (r.get("threshold_policy") in (None, "natural"))]
check("0.94--0.99 before and 0.86--0.87 after", *span(e01("before", "common"), "auc", 2), *span(e01("after", "common"), "auc", 2))
check("after preprocessing is 0.89--0.90", *span(e01("after", "xtts"), "auc", 2))
check("Text length alone gives 0.55", *span(e01("after", "common", "E01b"), "auc", 2))
raw = lambda models, arm: [result(m, arm, "common", t, d) for m in models for t in ("E08M", "E08U") for d in "AB"]
assert all(fmt(c["auc"], 3) == "1.000" for c in raw(MODELS, "matched_raw"))
assert all(int(c["miss"]) > 200 for c in raw(("SVM-7", "CNN"), "clean"))
check("look perfect on raw clips but miss most synthetic clips once the recordings are controlled")
check("all reach an AUC of at least 0.9998", "0.9998")
check("drop to 0.75--0.92 and miss 259 to 395 of 400", *span(raw(("SVM-7", "CNN"), "clean"), "auc", 2), *(f(int(c["miss"]) for c in raw(("SVM-7", "CNN"), "clean")) for f in (min, max)))
assert min(float(c["auc"]) for c in raw(("M5", "M6"), "clean")) > 0.997
low = lambda m, t="clean", d="A": result(m, "lowpass", "common", t, d)
check("the clean-trained SVM-7 of set A has an AUC of 0.770", fmt(low("SVM-7")["auc"], 3))
assert min(float(low(m)["auc"]) for m in ("CNN", "M6")) >= 0.998
check("miss 179 and 98 clips, while M5 misses 2", low("CNN")["miss"], low("M6")["miss"], low("M5")["miss"])
assert min(float(low(m, "E07", d)["auc"]) for m in MODELS for d in "AB") >= 0.9999
x = one("xtts_source_separability.csv", stage="after", metric="leading_silence_s", left="xtts", right="common_voice")
check("with an AUC of 0.96", fmt(x["auc_either_direction"], 2))
cut = [r for r in table("final_comparisons.csv") if r["comparison"].startswith("E09b") and r["seed"] == "42" and r["subset"] == "xtts" and r["model"] in MODELS]
size = lambda svm: sorted(-float(r["auc_difference"]) for r in cut if (r["model"] == "SVM-7") == svm)
check("lower by 0.022--0.049 for SVM-7 and by 0.0009--0.0035", fmt(size(True)[0], 3), fmt(size(True)[-1], 3), fmt(size(False)[0], 4), fmt(size(False)[-1], 4))
assert len(cut) == 16 and size(False)[0] > 0
lfcc = [one("final_comparisons.csv", comparison="E02: LFCC against MFCC", model="SVM-4", arm="g711+gsm+noise", subset="common", dataset=d) for d in "AB"]
check("lower by 0.067 (set A) and 0.091 (set B)", *(fmt(-float(r["auc_difference"]), 3) for r in lfcc))

# Data.
b = lambda metric: one("preprocessing_balance.csv", dataset="A", split="train", comparison="real vs all synthetic", metric=metric)
check("from 0.74 to $-0.01$ for duration and from $-0.79$ to $-0.10$ for level", *(fmt(b(m)[c], 2) for m in ("duration", "rms_dbfs") for c in ("before_smd", "after_smd")))
check(r"edge silence (1.89 to 0.69) and bandwidth ($-1.06$ to $-0.65$)", *(fmt(b(m)[c], 2) for m in ("edge_silence_s", "bandwidth_hz") for c in ("before_smd", "after_smd")))
check("at most 19 training clips", max(int(r["max_clips_per_speaker"]) for r in rows("split_summary.csv", split="train", source="common_voice")))
leak = table("leakage_checks.csv")
assert all(r["result"] == "pass" for r in leak)
check("All 38 automated checks passed", len(leak))
check("use 229 designed Alania voices", one("split_summary.csv", dataset="common", split="test", source="alania")["speakers"])
assert "XTTS reference voices in train or validation" in {r["check"] for r in leak}

# Signal processing and models, against the settings files.
f, pre, h, c, svm = (load(n) for n in ("features.yaml", "preprocessing.yaml", "hybrid.yaml", "cnn.yaml", "svm.yaml"))
check("$L=400$ samples (25 ms) with a hop of $S=160$ (10 ms)", f["stft"]["frame_length"], f["stft"]["frame_shift"])
check("zero-padded to $K=512$", f["stft"]["fft_size"])
check("MFCC and LFCC use $M=40$ filters", f["cepstrum"]["filters"])
check(r"for $q=0,\dots,19$", f["cepstrum"]["coefficients"] - 1)
check("with 80 Mel filters", f["log_mel"]["filters"])
check("order $p=16$", f["lpc"]["order"])
assert (f["cepstrum"]["log_floor"], f["log_mel"]["log_floor"], f["lpc"]["silent_mean_square"], f["delta"]["half_window"], f["cepstrum"]["high_hz"]) == (1e-10, 1e-10, 1e-8, 2, 8000.0)
check(r"$\min(-20-A,\,-1-P)$ dB")
assert (pre["target_rate_hz"], pre["resampling"]["stopband_attenuation_db"], pre["activity"]["range_db"], pre["trim"]["max_edge_seconds"], pre["level"]["active_rms_dbfs"], pre["level"]["peak_limit_dbfs"]) == (16000, 80, 40, 0.1, -20, -1)
size = f["cepstrum"]["coefficients"] * 3 * 2 * 2 + f["lpc"]["order"] * 2 + 5 * 2
size_classical = size
assert size == 282 and 768 * 2 + size == 1818
check("have 200,897 and 236,993 weights", *(f"{(n + 1) * 128 + 129 * 32 + 33:,}" for n in (1536, 1818)))
channels = [1, *c["architecture"]["channels"]]
check("(97,521 parameters)", f"{sum(9 * a * b + 2 * b for a, b in zip(channels, channels[1:])) + channels[-1] + 1:,}")
assert h["mlp"]["hidden"] == [128, 32] and h["mlp"]["dropout"] == [0.3, 0.2] and c["architecture"]["dropout"] == 0.3
check("batches of 64, at most 40 epochs and a patience of 6; the CNN uses 32, 25 and 5", *(s[k] for s in (h["mlp"], c["training"]) for k in ("batch_size", "max_epochs", "patience")))
assert all((s["optimizer"], s["learning_rate"], s["weight_decay"]) == ("AdamW", 1e-3, 1e-4) for s in (h["mlp"], c["training"]))
assert (svm["baseline"]["kernel"], svm["baseline"]["C"], svm["baseline"]["gamma"]) == ("rbf", 1.0, "scale")
layer = {r["layer"]: float(r["mean_common_bce"]) for r in rows("wavlm_layer_selection.csv", trained_on="A")}
assert sorted(layer, key=layer.get)[:2] == ["3", "6"]
check("(0.0028; next: layer 6, 0.0129)", fmt(layer["3"], 4), fmt(layer["6"], 4))
check(r"by up to 36\%", fmt(100 * float(one("wavlm_padding.csv", case="with longer clips", layer="3")["largest_relative_l2"]), 0))
draws = {r["bootstrap_draws"] for r in table("final_comparisons.csv") if not r["comparison"].startswith("E09b")}
assert draws == {"10000"} and {r["bootstrap_draws"] for r in cut} == {"2000"}

# Further statements.
missed = lambda source: 100 * float(one("preprocessing_summary.csv", split="all", source=source)["missed_share"])
check(r"keeps 14.6\% of the Common Voice, 7.4\% of the Alania and 10.3\% of the MMS clips below it", *(fmt(missed(s), 1) for s in ("common_voice", "alania", "mms")))
check("receives the 1,536 values", f"{2 * 768:,}")
check("receives 1,818 values", f"{2 * 768 + size_classical:,}")
cut_off = load("phase6c.yaml")["arms"]["lowpass"]
assert cut_off["cutoff_hz"] == 6500
check("(design attenuation 100 dB)", cut_off["attenuation_db"])
bands = lambda arm: [r for r in table("phase6c_top_bands_separation.csv") if (r["arm"], r["evaluated_on"], r["score"]) == (arm, "common", "LR on 16 clip statistics")]
check("gave an AUC of 0.64--0.66, against 0.91--0.93 before filtering", *span(bands("lowpass"), "auc", 2), *span(bands("clean"), "auc", 2))
check(r"The EER of 2.25\% shows only in retrospect", fmt(100 * float(g["eer"]), 2))
for m in MODELS:
    for arm, subset, t, d, n in (("gsm", "common", "E05", "A", "400"), ("clean", "xtts", "clean", "A", "400"), ("clean", "mms", "E05", "B", "100")):
        cell = result(m, arm, subset, t, d)
        assert cell["real_clips"] == cell["synthetic_clips"] == n

for problem in failures:
    print("FAIL", problem)
print(f"{checked} values compared, {len(failures)} problems")
raise SystemExit(bool(failures))
