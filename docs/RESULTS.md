# Results

All numbers come from the tables in `results/tables/`. `python scripts/verify_results.py` checks 92 stated values, `python scripts/check_paper_numbers.py` the values in the paper.

Terms: **AUC** measures ranking and needs no threshold. **EER** is descriptive, because its threshold comes from the test scores. **Miss** is a synthetic clip called genuine, **FA** a genuine clip called synthetic, both at the threshold frozen on validation. Counts are out of 400 clips per class, and out of 100 for MMS.

## Primary hypothesis: not supported

| Quantity (E05 training, set A, seed 42) | M6 | M5 | M6 - M5 | 95% CI | p |
|---|---|---|---|---|---|
| Mean AUC over G.711, GSM, DEMAND | 0.997546 | 0.998367 | **-0.000821** | [-0.001831, +0.000046] | 0.064 |
| Mean EER | 2.33% | 1.83% | +0.50 points | [-0.33, +1.31] | not tested |

- **The superiority of M6 was not shown.** This does not prove that the models are equivalent; no equivalence test was planned.
- The difference favours M5 in all six runs (sets A and B, seeds 42 to 44).
- **Secondary finding:** M6 is better in measured rooms, AUC 0.9969 against 0.9860, difference +0.0109 [+0.0052, +0.0177], Holm-adjusted p = 0.0008. This was not the primary endpoint and needs confirmation.

![M6 against M5](../results/figures/paper_fig3_m6_m5.png)

## Main tables

Cells: AUC / EER (%) / miss / FA. Set A and seed 42, except MMS (set B). AUC values below 1 are never rounded up to 1.

### Augmented training (E05)

| Test condition | SVM-7 | CNN | M5 (WavLM) | M6 (hybrid) |
|---|---|---|---|---|
| Alania, clean (known generator) | 0.9999 / 0.25 / 0 / 4 | 1.0000 / 0.00 / 0 / 3 | 0.9999 / 0.25 / 0 / 2 | 1.0000 / 0.00 / 0 / 1 |
| XTTS-v2, clean (unseen generator) | 0.9912 / 4.25 / 62 / 4 | 0.9971 / 2.25 / 47 / 3 | 0.9976 / 2.75 / 28 / 2 | 0.9989 / 2.00 / 21 / 1 |
| MMS, clean (unseen generator, set B) | 0.7831 / 29.00 / 95 / 4 | 0.9967 / 2.00 / 17 / 1 | 0.9996 / 1.00 / 8 / 0 | 1.0000 / 0.00 / 7 / 0 |
| G.711 A-law | 0.6198 / 40.25 / 400 / 0 | 0.9921 / 3.75 / 126 / 2 | 0.9998 / 1.00 / 14 / 0 | 0.9995 / 1.25 / 20 / 0 |
| GSM 06.10 | 0.5782 / 43.00 / 400 / 0 | 0.9676 / 9.50 / 346 / 1 | 0.9978 / 2.25 / 157 / 0 | 0.9961 / 3.50 / 159 / 0 |
| DEMAND noise | 0.9646 / 11.00 / 3 / 153 | 0.9776 / 7.25 / 3 / 173 | 0.9975 / 2.25 / 14 / 5 | 0.9971 / 2.25 / 5 / 14 |
| Measured rooms | 0.9763 / 9.00 / 62 / 18 | 0.9950 / 3.50 / 21 / 6 | 0.9860 / 5.50 / 45 / 10 | 0.9969 / 2.50 / 40 / 1 |

### Clean training

| Test condition | SVM-7 | CNN | M5 (WavLM) | M6 (hybrid) |
|---|---|---|---|---|
| Alania, clean (known generator) | 0.9999 / 0.50 / 0 / 2 | 1.0000 / 0.00 / 0 / 0 | 0.9999 / 0.25 / 1 / 0 | 0.9999 / 0.25 / 1 / 0 |
| XTTS-v2, clean (unseen generator) | 0.9935 / 3.50 / 51 / 2 | 0.9983 / 2.25 / 84 / 0 | 0.9982 / 2.00 / 36 / 0 | 0.9993 / 1.50 / 26 / 0 |
| MMS, clean (unseen generator, set B) | 0.8998 / 17.00 / 92 / 4 | 0.9978 / 2.00 / 26 / 0 | 0.9997 / 1.00 / 4 / 0 | 1.0000 / 0.00 / 5 / 0 |
| G.711 A-law | 0.6045 / 41.50 / 400 / 0 | 0.9919 / 4.50 / 47 / 8 | 0.9999 / 0.25 / 9 / 0 | 0.9997 / 1.50 / 119 / 0 |
| GSM 06.10 | 0.5594 / 45.50 / 400 / 0 | 0.9690 / 9.50 / 298 / 0 | 0.9999 / 0.25 / 175 / 0 | 0.9959 / 3.50 / 377 / 0 |
| DEMAND noise | 0.8599 / 24.25 / 128 / 56 | 0.8899 / 19.50 / 131 / 40 | 0.9808 / 6.25 / 123 / 1 | 0.9777 / 8.25 / 69 / 8 |
| Measured rooms | 0.8625 / 22.00 / 278 / 11 | 0.9875 / 3.75 / 321 / 0 | 0.9154 / 16.25 / 356 / 0 | 0.9718 / 9.00 / 271 / 0 |

![AUC and missed clips](../results/figures/paper_fig2_threshold.png)

## What the tables show

- **Known generator:** all four models are at the ceiling, so this test cannot separate them.
- **Unseen generators:** ranking stays high for XTTS-v2 (0.989-0.999 over sets and training conditions), but 17-84 of 400 clips are missed. SVM-7 without MMS in training misses 92 of 100 MMS clips. M5 and M6 miss few MMS clips on **clean audio only**, see the next section.
- **GSM:** M5 with augmented training has an AUC of 0.9978 and still misses 157 of 400 clips. The threshold does not transfer. The other rule fixed in advance, a threshold of zero, gives 117 of 400 at the same AUC, so many clips are missed under both rules, but the number depends on the threshold. Over three seeds the misses are 138-158 (M5), 159-266 (M6) and 53-346 (CNN).
- **Classical features fail under telephone coding:** SVM-7 has an AUC of 0.55-0.62 for G.711 and GSM (common test clips, sets A and B, clean and augmented training).
- **Augmentation** raises the mean AUC over the three unseen channels for all four models, by 0.0048 to 0.0462 (Holm-adjusted p ≤ 0.0008). It also doubles the number of training clips, so the cause is not isolated. It raises false alarms in noise for SVM-7 (56 to 153) and the CNN (40 to 173).

## Unseen generator and unseen channel together

MMS clips, models trained without MMS (set B), augmented training, frozen threshold. Misses are out of 100 clips.

| Model | Clean, seed 42: AUC / misses | GSM, seed 42: AUC / misses | GSM misses, seeds 42 / 43 / 44 |
|---|---|---|---|
| M5 | 0.9996 / 8 | 0.9875 / 98 | 98 / 96 / 98 |
| M6 | 1.0000 / 7 | 0.9441 / 100 | 100 / 99 / 100 |

- **The clean result does not carry over to coded audio.** The ranking stays fairly high, but almost every clip is missed.
- **Comparison:** models that saw MMS in training (set A, seed 42) still miss 54 (M5) and 66 (M6) of these clips under GSM.
- **Limits:** MMS has one synthetic voice. No interaction between generator and channel was tested, and these numbers do not show a cause.
- **Clean audio over all runs:** 2 to 21 misses for M5 and M6 over both training conditions and three seeds; 4 to 8 with seed 42.

Source: `results/tables/final_results.csv`, rows with `subset=mms` and `threshold_policy=frozen`.

## Shortcut sensitivity

- **E01:** seven recording measurements alone reach an AUC of 0.94-0.99 on Alania before preprocessing and 0.86-0.87 after it. Text length alone gives 0.55. Shortcuts were reduced, not removed.
- **E08:** SVM-7 and CNN trained on raw audio reach 1.000 on raw test audio, but 0.75-0.92 on the controlled version of the same clips, where they miss 259-395 of 400.
- **E07:** after a 6.5 kHz low-pass, clean-trained SVM-7 falls to 0.770 (set A). Models retrained on low-passed audio return to at least 0.9999.
- **E09b:** without leading silence the XTTS AUC falls by 0.022-0.049 for SVM-7 and by 0.0009-0.0035 for the others.
- **E02:** LFCC shows no consistent advantage over MFCC. With deltas and clean training it is lower by 0.067 (A) and 0.091 (B) on the unseen channels.

These results describe sensitivity. They do not prove what a model uses.

## Figures

All files are in `results/figures/`. They show aggregates; none contains audio, a sentence or an identifier.

| File | Content |
|---|---|
| `paper_fig1_pipeline`, `cnn_architecture`, `hybrid_architecture` | System and models |
| `paper_fig2_threshold`, `paper_fig3_m6_m5` | Figures of the paper |
| `final_primary`, `final_m6_m5_auc`, `final_m6_m5_eer` | M6 against M5 |
| `final_roc`, `final_det` | ROC and DET curves |
| `final_generators` | Known and unseen generators |
| `final_robustness_A`, `final_robustness_B`, `final_snr` | Channels, clean against augmented training, noise level |
| `final_confusion_clean`, `final_confusion_E05` | Confusion matrices at the frozen threshold |
| `final_seeds` | Spread over three seeds |
| `final_e08_preparation`, `final_e09b`, `e01_auc`, `preprocessing_smd`, `xtts_edge_silence` | Shortcut experiments and controls |
| `features_filter_banks`, `svm_mfcc_lfcc`, `hybrid_layer_selection`, `hybrid_model_comparison` | Filter banks and validation results |

`python scripts/plot_results.py` redraws the 12 `final_*` figures that need only tables. ROC and DET curves need one score per recording; these scores are not published.

## Tables

| File in `results/tables/` | Content |
|---|---|
| `final_results.csv` | Every model, condition, subset and threshold (3,576 rows) |
| `final_comparisons.csv`, `final_primary.csv` | Paired differences with intervals; the primary comparison |
| `final_seed_spread.csv`, `final_e01.csv`, `final_e09b.csv` | Seeds, shortcut baseline, leading silence |
| `final_model_inventory.csv` | 154 models with thresholds and file hashes (files not published) |
| `final_claims.csv` | The 92 stated values |
| `split_*`, `leakage_checks.csv`, `preprocessing_*` | Dataset composition, balance and checks |
| `feature_*`, `wavlm_*` | Feature sizes, numerical validation, layer selection, padding study |
| `svm_*`, `cnn_*`, `hybrid_*`, `model_comparison.csv`, `e01_*` | Validation results |
| `phase6c_*` | Validation results of E05, E07, E08 and E09 |
| `robustness_*`, `room_filter_*`, `leading_silence_*`, `xtts_*` | Technical checks of the test material |
