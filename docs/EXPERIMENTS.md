# Experimental design

## Research questions

1. Can differences in text, speaker identity or recording conditions explain part of the apparent detection performance?
2. How does performance change when synthetic speech comes from a generator never used for training or model selection?
3. Does adding classical acoustic information to learned speech representations improve robustness under unseen codecs and noise?

## Experiments

| ID | Question | Kept equal |
|---|---|---|
| E01 | How well do duration, silence, level, bandwidth or text length alone separate the classes? (diagnostic, not a detector) | Clips, splits |
| E02 | LFCC against MFCC | SVM settings |
| E03 | SVM, CNN, WavLM and hybrid models | Clips, augmentation |
| E04 | Known generators against unseen XTTS-v2 | Genuine test clips, frozen thresholds |
| E05 | Clean against augmented training, tested on G.711, GSM, DEMAND noise and measured rooms | Source clips |
| E06 | Training with (set A) and without MMS (set B) | Common subset |
| E07 | 6.5 kHz low-pass on both classes | Clips, models, filter |
| E08 | Raw against controlled audio; M = matched clips, U = random draw without matching | Models, test clips |
| E09 | 0 ms instead of 100 ms edge margin | Clips, other preprocessing |
| E09b | Leading silence removed at test time | Models, thresholds |

## Splits

`tools/build_splits.py`, seed 42:

1. Speakers, designed voices and text groups are assigned to one part (training, validation or test) before any clip is chosen. A text group links sentences whose character-trigram Jaccard similarity is at least 0.7.
2. Clips are matched in cells of 1 s trimmed duration (1-7 s) and 10 characters (20-109), then to the nearest genuine clip in the cell. The small parts choose first.
3. A *core pair* (genuine and Alania) belongs to A and B. A *swap triplet* (genuine, MMS, Alania replacement) puts the MMS clip in A and the replacement in B.
4. At most 20 clips per genuine speaker are allowed.

`tools/validate_splits.py` checks the result independently: 38 of 38 checks passed (`results/tables/leakage_checks.csv`). The single MMS voice in all parts is a documented exception.

## Training conditions

| Name in tables | Training audio |
|---|---|
| `clean` | 8,000 processed clips |
| `E05` | The same clips plus one distorted copy each: MP3, Opus, point-source noise at 5-20 dB, or a simulated room |
| `E07`, `E09`, `E08M`, `E08U` | Audio of that experiment instead of the clean clips |

All clips of a pair receive the same distortion and parameters. Test codecs, noises and rooms never occur in training.

## Final test

The rules were written and hashed before any final test score existed: [FINAL_EVALUATION_PROTOCOL.md](FINAL_EVALUATION_PROTOCOL.md). Validation results were already known, so **this is not an independent preregistration**.

- **Primary hypothesis:** M6 has a higher mean ROC-AUC than M5 over G.711, GSM and DEMAND noise (E05 training, set A, seed 42). It counts as supported only if the 95% interval lies above 0.
- **Secondary families** with Holm correction: S1, M6 against M5 per channel; S2, augmented against clean training; S3, XTTS against Alania. Everything else is exploratory.
- **Uncertainty:** paired cluster bootstrap over speakers and voices, 10,000 draws (2,000 for E09b).
- **Metrics:** ROC-AUC, EER (descriptive; its threshold comes from test scores), and accuracy, precision, recall, F1, FPR and FNR at the frozen threshold.

## Names in code and files

Some file names keep the order in which the study was done. They were not renamed, because tools, configuration and tables refer to them.

| Name | Meaning |
|---|---|
| `phase6c` in tool, configuration and table names | Controlled training experiments E05, E07, E08 and E09, evaluated on validation clips |
| `final_*` | Final test |
| "arm" | One audio condition of the clips, for example `lowpass` or `gsm` |
| `common`, `mms`, `xtts` | Test subsets; `common` is 400 genuine and 400 Alania clips |
| `margin0`, `onset` | Audio of E09 and E09b |
| `frozen`, `natural` | Threshold from validation; threshold 0 |
| `D21`, `D25`, "Phase 5A" in a few strings | Internal labels of the study: a later extension of the Alania pool, the exclusion of 44.1 kHz clips, and the WavLM extraction step |
