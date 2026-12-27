"""Compare the numbers written in the report text with the published tables and settings.

Every entry holds a text fragment that must occur in the report and the values that must occur in it.
The values are recomputed here from the source, with half-up rounding.
Run from any folder:  python scripts/check_paper_numbers.py
"""
import re
from decimal import ROUND_HALF_UP, Decimal

import yaml

from paper_data import MODELS, REPORT, ROOT, m6_m5, one, result, rows, table

CONFIG = ROOT / "configs"
TEXT = " ".join(" ".join(p.read_text(encoding="utf-8").split()) for p in sorted((REPORT / "sections").glob("*.tex")))
TEXT = TEXT.replace("~", " ").replace("{,}", ",").replace("\\squeeze ", "")
failures, checked = [], 0


def fmt(value, digits, sign=False):
    d = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{d:+}" if sign else f"{d}"


def check(fragment, *values):
    """The fragment must be in the text and contain every value as a complete number."""
    global checked
    if fragment not in TEXT:
        failures.append(f"not in the text: {fragment}")
    for value in values:
        checked += 1
        if not re.search(rf"(?<![\d.]){re.escape(str(value))}(?!\.?\d)", fragment):
            failures.append(f"{value} missing in: {fragment}")


def claim(fragment, truth):
    """A statement without a number of its own: it must be in the text and hold in the source."""
    global checked
    checked += 1
    if fragment not in TEXT:
        failures.append(f"not in the text: {fragment}")
    if not truth:
        failures.append(f"not true in the source: {fragment}")


def load(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def span(cells, field, digits):
    v = [float(c[field]) for c in cells]
    return fmt(min(v), digits), fmt(max(v), digits)


SEEDS = (42, 43, 44)

# Primary comparison.
p = one("final_primary.csv")
check("Mean AUC for M6 was 0.997546 and for M5 was 0.998367", fmt(p["auc_left"], 6), fmt(p["auc_right"], 6))
assert float(p["auc_left"]) < float(p["auc_right"])
check(r"Difference was $\delta=-0.000821$, 95\% CI $[-0.001831,+0.000046]$, $p=0.064$", fmt(p["auc_difference"], 6), fmt(p["auc_ci_low"], 6), fmt(p["auc_ci_high"], 6), fmt(p["auc_p"], 3))
check(r"average AUC did not improve (difference $-0.0008$, 95\% CI $[-0.0018,+0.00005]$)", fmt(p["auc_difference"], 4), fmt(p["auc_ci_low"], 4), fmt(p["auc_ci_high"], 5))
check(r"Mean EER was 2.33\% for M6 and 1.83\% for M5, with a difference of $+0.50$ percentage points $[-0.33,+1.31]$",
      *(fmt(100 * float(p[c]), 2) for c in ("eer_left", "eer_right", "eer_difference", "eer_ci_low", "eer_ci_high")))
claim("The primary hypothesis was not supported.", p["supported"].lower() in ("0", "false"))
claim("Zero was contained in both intervals", float(p["auc_ci_low"]) < 0 < float(p["auc_ci_high"]) and float(p["eer_ci_low"]) < 0 < float(p["eer_ci_high"]))
claim("Performance in all six trials (2 sets, 3 seeds) was superior for M5", all(float(m6_m5("g711+gsm+noise", d, s)["auc_difference"]) < 0 for d in "AB" for s in SEEDS))

# Secondary comparison.
r = m6_m5("reverb")
check(r"In measured rooms M6 achieved higher AUC (0.996944) as compared to M5 (0.986006) resulting in a difference of $+0.010938$ $[0.005188,0.017740]$, Holm corrected $p$ value of 0.0008",
      *(fmt(r[c], 6) for c in ("auc_left", "auc_right", "auc_difference", "auc_ci_low", "auc_ci_high")), fmt(r["auc_p_holm"], 4))
claim("Here superiority was shown by M6 in all six trials", all(float(m6_m5("reverb", d, s)["auc_difference"]) > 0 for d in "AB" for s in SEEDS))
claim("No difference on the other channels was statistically significant", all(float(m6_m5(a)["auc_p_holm"]) > 0.05 for a in ("g711", "gsm", "noise")))
claim("M6 was superior to M5 on samples in measured room conditions", float(r["auc_p_holm"]) < 0.05)

# Threshold transfer under GSM.
g = result("M5", "gsm")
check(r"Under GSM, the augmented M5 achieves an AUC of 0.997787 and an EER of 2.25\%", fmt(g["auc"], 6), fmt(100 * float(g["eer"]), 2))
check(r"M5 misses 157 of the 400 synthetic samples (39.25\%), without false alarms, corresponding to an accuracy of 80.375\% and recall of 60.75\%, F1 of 0.756",
      g["miss"], g["synthetic_clips"], fmt(100 * float(g["fnr"]), 2), fmt(100 * float(g["accuracy"]), 3), fmt(100 * float(g["recall"]), 2), fmt(g["f1"], 3))
assert g["false_alarm"] == "0"
check("M5 obtained an AUC of 0.998, but missed 157 of 400 fake clips", fmt(g["auc"], 3), g["miss"], g["synthetic_clips"])
check(r"but 39.25\% of synthetic instances are missed", fmt(100 * float(g["fnr"]), 2))
check("M6 and the CNN miss 159 and 346 examples respectively", result("M6", "gsm")["miss"], result("CNN", "gsm")["miss"])
seeds = {m: sorted(int(result(m, "gsm", seed=s)["miss"]) for s in SEEDS) for m in ("M5", "M6", "CNN")}
check("Across three seeds, M5 missed 138--158 samples, M6 159--266 and the CNN 53--346", *(x for m in ("M5", "M6", "CNN") for x in (seeds[m][0], seeds[m][2])))
check("Trained on set B with seed 42, M5 missed 182, whereas M6 missed 386", result("M5", "gsm", dataset="B")["miss"], result("M6", "gsm", dataset="B")["miss"])
check(r"EER of 2.25\% indicates that there may be threshold values other than the chosen one", fmt(100 * float(g["eer"]), 2))

# Known and unseen generators.
worst = [int(result("M6", "clean", "common", "clean", "A", s)["miss"]) for s in SEEDS]
claim("Results are for seed 42 unless noted.", max(worst) == 3 and worst[0] < 3)   # With seed 44, M6 misses 3 Alania clips, not 2.
grid = [(m, t, d) for m in MODELS for t in ("clean", "E05") for d in "AB"]
known = [result(m, "clean", "common", t, d) for m, t, d in grid]
lowest = min(float(c["auc"]) for c in known)
claim("all models obtained AUC of 0.9998 or higher", lowest >= 0.9998)
check("all models achieved a minimum AUC of 0.9998, with the highest error being 2 misses and 5 false alarms out of 400 clips each across both training conditions and both sets",
      f"{int(lowest * 10_000) / 10_000}", max(int(c["miss"]) for c in known), max(int(c["false_alarm"]) for c in known), known[0]["real_clips"])
xtts = [result(m, "clean", "xtts", t, d) for m, t, d in grid]
check("with AUCs between 0.9896 and 0.9993", *span(xtts, "auc", 4))
check("17 to 84 out of 400 XTTS instances are missed in comparison to at most 2 Alania instances", min(int(c["miss"]) for c in xtts), max(int(c["miss"]) for c in xtts), xtts[0]["synthetic_clips"], max(int(c["miss"]) for c in known))
s3 = [r for r in table("final_comparisons.csv") if r["family"] == "S3"]
assert len(s3) == 8 and {r["dataset"] for r in s3} == {"A"}
claim("All comparisons to Alania in set A are statistically significant", all(float(r["auc_p_holm"]) < 0.05 for r in s3))
check(r"differences between $-0.0088$ and $-0.0007$ have adjusted $p$-value $\le0.0016$", *span(s3, "auc_difference", 4), fmt(max(float(r["auc_p_holm"]) for r in s3), 4))
c = result("CNN", "clean", "xtts", "clean")
check(r"Ranking XTTS clips with AUC of 0.998, the model missed 21\% of the clips", fmt(c["auc"], 3), fmt(100 * float(c["fnr"]), 0))
check("SVM-7 is unable to detect 92 out of 100 MMS instances", *(result("SVM-7", "clean", "mms", "clean", "B")[k] for k in ("miss", "synthetic_clips")))
claim("misses none when MMS is included in the training set (set A)", result("SVM-7", "clean", "mms", "clean", "A")["miss"] == "0")
mms = lambda *which: [int(result(m, "clean", "mms", t, "B", s)["miss"]) for m in ("M5", "M6") for t in ("clean", "E05") for s in which]
check("miss 4 to 8 instances for seed 42, and 2 to 21 instances across other seeds for both training scenarios", min(mms(42)), max(mms(42)), min(mms(43, 44)), max(mms(43, 44)))

# Unseen generator and unseen channel together: MMS clips under GSM, models trained on set B.
both = {(m, s): result(m, "gsm", "mms", "E05", "B", s) for m in ("M5", "M6") for s in SEEDS}
dry = {m: result(m, "clean", "mms", "E05", "B")["miss"] for m in ("M5", "M6")}
claim("the augmented M5 and M6 on set B miss almost all examples at the chosen threshold", min(int(r["miss"]) for r in both.values()) >= 96)
check("M5 misses 98 examples of the 100 clips (clean: 8) and M6 misses all 100 clips (clean: 7) with corresponding AUC of 0.9875 and 0.9441",
      both["M5", 42]["miss"], both["M5", 42]["synthetic_clips"], dry["M5"], both["M6", 42]["miss"], dry["M6"], fmt(both["M5", 42]["auc"], 4), fmt(both["M6", 42]["auc"], 4))
check("For seed 43 and 44, M5 misses 96 and 98 clips, respectively, while M6 misses 99 and 100", *(both[m, s]["miss"] for m in ("M5", "M6") for s in (43, 44)))
check("models miss 54 (M5) and 66 (M6) examples for seed 42", *(result(m, "gsm", "mms")["miss"] for m in ("M5", "M6")))
claim("(yet still AUC was above 0.94)", min(float(r["auc"]) for r in both.values()) > 0.94)

# Second fixed threshold rule (zero) for the central GSM result.
zero = [r for r in table("final_results.csv") if (r["model"], r["trained"], r["dataset"], r["seed"], r["arm"], r["subset"], r["threshold_policy"]) == ("M5", "E05", "A", "42", "gsm", "common", "natural")]
assert len(zero) == 1 and float(zero[0]["threshold"]) == 0 and zero[0]["auc"] == g["auc"]
check(r"rule of a zero threshold, M5 (set A, seed 42) missed 117 clips (29.25\%)", zero[0]["miss"], fmt(100 * float(zero[0]["fnr"]), 2))

# Channels.
svm = [result("SVM-7", a, "common", t, d) for a in ("g711", "gsm") for t in ("clean", "E05") for d in "AB"]
check("producing AUC values in the 0.55--0.62 range", *span(svm, "auc", 2))
claim("SVM-7 misses all synthetic examples on set A", all(result("SVM-7", a, "common", t)["miss"] == "400" for a in ("g711", "gsm") for t in ("clean", "E05")))
check("missed by clean-trained M4 as well (399 and 400 of 400, respectively)", result("M4", "g711", trained="clean")["miss"], result("M4", "gsm", trained="clean")["miss"])
s2 = {r["model"]: r for r in table("final_comparisons.csv") if r["family"] == "S2"}
assert min(s2, key=lambda m: float(s2[m]["auc_difference"])) == "M5" and max(s2, key=lambda m: float(s2[m]["auc_difference"])) == "SVM-7"
check(r"by 0.0048 to 0.0462 (M5 to SVM-7) with adjusted $p\le0.0008$, on set A", fmt(s2["M5"]["auc_difference"], 4), fmt(s2["SVM-7"]["auc_difference"], 4), fmt(max(float(r["auc_p_holm"]) for r in s2.values()), 4))
gain = lambda arm: float(result("M5", arm)["auc"]) - float(result("M5", arm, trained="clean")["auc"])
claim("While AUC of M5 increased for noise", gain("noise") > 0 > gain("gsm"))
check("for GSM it decreased from 0.99997 to 0.9978", fmt(result("M5", "gsm", trained="clean")["auc"], 5), fmt(g["auc"], 4))
check("On DEMAND, false alarms increased from 56 to 153 for SVM-7 and from 40 to 173 for the CNN", *(result(m, "noise", trained=t)["false_alarm"] for m in ("SVM-7", "CNN") for t in ("clean", "E05")))

# Shortcut experiments.
e01 = lambda pre, sub, feat="E01a": [r for r in table("final_e01.csv") if (r["preprocessing"], r["subset"], r["features"]) == (pre, sub, feat) and (r.get("threshold_policy") in (None, "natural"))]
check("AUC of 0.94--0.99 prior to preprocessing and 0.86--0.87 after", *span(e01("before", "common"), "auc", 2), *span(e01("after", "common"), "auc", 2))
check("For XTTS this is 0.89--0.90 after preprocessing", *span(e01("after", "xtts"), "auc", 2))
check("Text length alone produces an AUC of 0.55", *span(e01("after", "common", "E01b"), "auc", 2))
raw = lambda models, arm: [result(m, arm, "common", t, d) for m in models for t in ("E08M", "E08U") for d in "AB"]
check("Detectors trained on raw audio have an AUC of 1.000 on the raw test clips", *{fmt(c["auc"], 3) for c in raw(MODELS, "matched_raw")})
check("SVM-7 and CNN have lower AUCs (0.75--0.92) on the controlled test clips, missing 259 to 395 of the 400 synthetic test clips", *span(raw(("SVM-7", "CNN"), "clean"), "auc", 2), *(f(int(c["miss"]) for c in raw(("SVM-7", "CNN"), "clean")) for f in (min, max)))
claim("whereas M5 and M6 remain above 0.997", min(float(c["auc"]) for c in raw(("M5", "M6"), "clean")) > 0.997)
claim("they performed flawlessly on raw data test cases", all(c["miss"] == c["false_alarm"] == "0" for c in raw(("SVM-7", "CNN"), "matched_raw")))
claim("yet missed most synthetic clips in controlled cases", all(int(c["miss"]) > 200 for c in raw(("SVM-7", "CNN"), "clean")))
low = lambda m, t="clean", d="A": result(m, "lowpass", "common", t, d)
check("For set A, the clean-trained SVM-7 drops to 0.770 AUC", fmt(low("SVM-7")["auc"], 3))
claim("whereas CNN and M6 remain at $>$0.998 AUC", min(float(low(m)["auc"]) for m in ("CNN", "M6")) > 0.998)
check("but miss 179 and 98 test clips, respectively. M5 missed only 2 test clips", low("CNN")["miss"], low("M6")["miss"], low("M5")["miss"])
claim("Retrained on the filtered audio, all four classifiers score $>$0.9999 AUC on test clips", min(float(low(m, "E07", d)["auc"]) for m in MODELS for d in "AB") > 0.9999)
claim("M6 missed more low pass filtered audio clips than M5", int(low("M6")["miss"]) > int(low("M5")["miss"]))
bands = lambda arm: [r for r in table("phase6c_top_bands_separation.csv") if (r["arm"], r["evaluated_on"], r["score"]) == (arm, "common", "LR on 16 clip statistics")]
check("the top four log-Mel bands score 0.64--0.66 AUC, down from 0.91--0.93 AUC before filtering", *span(bands("lowpass"), "auc", 2), *span(bands("clean"), "auc", 2))
x = one("xtts_source_separability.csv", stage="after", metric="leading_silence_s", left="xtts", right="common_voice")
check("separated from XTTS clips with an AUC of 0.96 by lead silence alone", fmt(x["auc_either_direction"], 2))
cut = [r for r in table("final_comparisons.csv") if r["comparison"].startswith("E09b") and r["seed"] == "42" and r["subset"] == "xtts" and r["model"] in MODELS]
size = lambda svm: sorted(-float(r["auc_difference"]) for r in cut if (r["model"] == "SVM-7") == svm)
check("Removing lead silence dropped AUC by 0.022--0.049 for SVM-7 and 0.0009--0.0035 for the rest (both sets and conditions)", fmt(size(True)[0], 3), fmt(size(True)[-1], 3), fmt(size(False)[0], 4), fmt(size(False)[-1], 4))
assert len(cut) == 16 and size(False)[0] > 0
lfcc = [one("final_comparisons.csv", comparison="E02: LFCC against MFCC", model="SVM-4", arm="g711+gsm+noise", subset="common", dataset=d) for d in "AB"]
check("LFCC gave AUCs 0.067 and 0.091 lower than MFCC on unseen codecs and noise, for sets A and B respectively", *(fmt(-float(r["auc_difference"]), 3) for r in lfcc))

# Data.
b = lambda metric: one("preprocessing_balance.csv", dataset="A", split="train", comparison="real vs all synthetic", metric=metric)
check("clips (set A) were 0.74 and $-0.79$ respectively. Following pre-processing, these were $-0.01$ and $-0.10$", *(fmt(b(m)[c], 2) for c in ("before_smd", "after_smd") for m in ("duration", "rms_dbfs")))
check("remained higher for real clips (0.69 as opposed to 1.89 originally) and frequency range for synthetic clips ($-0.65$ as opposed to $-1.06$)", *(fmt(b(m)[c], 2) for m in ("edge_silence_s", "bandwidth_hz") for c in ("after_smd", "before_smd")))
training = rows("split_summary.csv", split="train")
check("Speakers can have a maximum of 19 clips in the training set", max(int(r["max_clips_per_speaker"]) for r in training if r["source"] != "mms"))
check("we use the 8,000 training clips of a set", *{f"{sum(int(r['clips']) for r in training if r['dataset'] == d):,}" for d in "AB"})
leak = table("leakage_checks.csv")
assert all(r["result"] == "pass" for r in leak)
check("The automated checks (total 38) were all passed", len(leak))
claim("texts with at least 0.7 character trigram (Jaccard) similarity are kept in the same split", any("Jaccard >= 0.7" in r["check"] for r in leak))
check("400 clips of XTTS-v2 were generated with 229 unseen reference speakers from Alania", 400, one("split_summary.csv", dataset="common", split="test", source="alania")["speakers"])
assert "XTTS reference voices in train or validation" in {r["check"] for r in leak}

# Signal processing and models, against the settings files.
f, pre, h, c, svm = (load(n) for n in ("features.yaml", "preprocessing.yaml", "hybrid.yaml", "cnn.yaml", "svm.yaml"))
check("frames of duration $L=400$ samples (25 ms) with a hop of $S=160$ samples (10 ms)", f["stft"]["frame_length"], f["stft"]["frame_shift"])
check("zero-padded to $K=512$", f["stft"]["fft_size"])
check("MFCC and LFCC coefficients are extracted using $M=40$ filters", f["cepstrum"]["filters"])
check(r"for $q=0,\dots,19$", f["cepstrum"]["coefficients"] - 1)
check("using 80 Mel filters", f["log_mel"]["filters"])
check("order $p=16$", f["lpc"]["order"])
assert (f["cepstrum"]["log_floor"], f["log_mel"]["log_floor"], f["lpc"]["silent_mean_square"], f["delta"]["half_window"], f["cepstrum"]["high_hz"]) == (1e-10, 1e-10, 1e-8, 2, 8000.0)
claim(r"modeled over $\pm2$ frames", f["delta"]["half_window"] == 2)
claim("Frames below $-80$ dBFS", f["lpc"]["silent_mean_square"] == 1e-8)
check("resampled to 16 kHz using a polyphase Kaiser low-pass filter with 80 dB attenuation", pre["target_rate_hz"] // 1000, int(pre["resampling"]["stopband_attenuation_db"]))
check("if it is within 40 dB of the maximum speech frame", int(pre["activity"]["range_db"]))
check("limited to a maximum duration of 0.1 s", pre["trim"]["max_edge_seconds"])
check(r"$\min(-20-A,\,-1-P)$ dB", -int(pre["level"]["active_rms_dbfs"]), -int(pre["level"]["peak_limit_dbfs"]))
missed = lambda source: 100 * float(one("preprocessing_summary.csv", split="all", source=source)["missed_share"])
check(r"This limit is not reached in 14.6\% of the Common Voice database, 7.4\% of the Alania database and 10.3\% of the MMS database", *(fmt(missed(s), 1) for s in ("common_voice", "alania", "mms")))
classical = f["cepstrum"]["coefficients"] * 3 * 2 * 2 + f["lpc"]["order"] * 2 + 5 * 2
check("This leads to 282 values", classical)
check("was trained with 282 elements, RBF kernel, $C=1$, $\\gamma=1/282$", classical, int(svm["baseline"]["C"]))
assert (svm["baseline"]["kernel"], svm["baseline"]["gamma"]) == ("rbf", "scale")
check(r"$\mathbf{z}_W$ with 1536 elements is the input to M5", 2 * 768)
check(r"\mathbb{R}^{1818}", 2 * 768 + classical)
check("200,897 and 236,993 parameters are learned by M5 and M6 respectively", *(f"{(n + 1) * 128 + 129 * 32 + 33:,}" for n in (2 * 768, 2 * 768 + classical)))
channels = [1, *c["architecture"]["channels"]]
check("channel dimensions of 16, 32, 64, and 128", *channels[1:])
check("97,521 total learnable parameters", f"{sum(9 * a * b + 2 * b for a, b in zip(channels, channels[1:])) + channels[-1] + 1:,}")
check(r"dropout layer (30\%)", int(100 * c["architecture"]["dropout"]))
check(r"MLPs with 128 and 32 nodes in hidden layers with ReLUs and dropout of 30\% and 20\%", *h["mlp"]["hidden"], *(int(100 * v) for v in h["mlp"]["dropout"]))
check("batch size 64 for at most 40 epochs with early stopping patience of 6 epochs", *(h["mlp"][k] for k in ("batch_size", "max_epochs", "patience")))
check("batch size 32, at most 25 epochs and early stopping patience of 5 epochs", *(c["training"][k] for k in ("batch_size", "max_epochs", "patience")))
claim("AdamW optimizer (learning rate $10^{-3}$, weight decay $10^{-4}$)", all((s["optimizer"], s["learning_rate"], s["weight_decay"]) == ("AdamW", 1e-3, 1e-4) for s in (h["mlp"], c["training"])))
layer = {r["layer"]: float(r["mean_common_bce"]) for r in rows("wavlm_layer_selection.csv", trained_on="A")}
assert sorted(layer, key=layer.get)[:2] == ["3", "6"]
claim("Layers 3, 6, 9 and 12 were evaluated", sorted(layer, key=int) == ["3", "6", "9", "12"])
check("Layer 3 was most effective with loss of 0.0028 (next: layer 6, loss 0.0129)", fmt(layer["3"], 4), fmt(layer["6"], 4))
pad = one("wavlm_padding.csv", case="with longer clips", layer="3")
check(r"For 9 clips in a check, use of padding resulted in deviations of layer 3 embeddings of up to 36\%", pad["clips"], fmt(100 * float(pad["largest_relative_l2"]), 0))

# Experimental design.
snr = load("robustness.yaml")["snr_db"]
check("additive point source noise between 5 and 20 dB SNR", min(snr), max(snr))
check("DEMAND noise (between 5 and 20 dB SNR)", min(snr), max(snr))
doc = lambda name: (ROOT / "docs" / name).read_text(encoding="utf-8")
claim("246 different measured room responses", "246 measured responses from SLR28" in doc("DATASETS.md"))
claim("20--109 characters", "10 characters (20-109)" in doc("EXPERIMENTS.md"))
cut_off = load("phase6c.yaml")["arms"]["lowpass"]
check("cutoff frequency of 6.5 kHz with 100 dB attenuation", fmt(cut_off["cutoff_hz"] / 1000, 1), cut_off["attenuation_db"])
draws = {r["bootstrap_draws"] for r in table("final_comparisons.csv") if not r["comparison"].startswith("E09b")}
check("10,000 speaker/voice resamples (2,000 for the silence test)", *(f"{int(d):,}" for d in draws | {r["bootstrap_draws"] for r in cut}))
for m in MODELS:
    for arm, subset, t, d, n in (("gsm", "common", "E05", "A", "400"), ("clean", "xtts", "clean", "A", "400"), ("clean", "mms", "E05", "B", "100")):
        cell = result(m, arm, subset, t, d)
        assert cell["real_clips"] == cell["synthetic_clips"] == n

for problem in failures:
    print("FAIL", problem)
print(f"{checked} values and statements compared, {len(failures)} problems")
raise SystemExit(bool(failures))
