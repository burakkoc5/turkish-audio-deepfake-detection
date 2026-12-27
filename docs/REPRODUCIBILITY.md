# Reproducibility

## What can be checked without any dataset

After the installation in the [README](../README.md):

| Command | Checks | Needs |
|---|---|---|
| `python -X utf8 scripts/verify_results.py` | 92 stated values against the published tables | Python only |
| `python -X utf8 scripts/check_paper_numbers.py` | 211 values and statements in the paper text against tables, configuration and documents | PyYAML |
| `python -X utf8 scripts/smoke_test.py` | Preprocessing, features and untrained models on generated audio | `requirements.txt`; FFmpeg for one step |
| `python -X utf8 scripts/plot_results.py --output build/figures` | Redraws 12 result figures from the tables | `requirements.txt` |
| `python -X utf8 scripts/make_paper_tables.py`, `scripts/make_paper_figures.py` | Rewrites tables and figures of the paper | `requirements.txt` |
| `python -X utf8 -m unittest discover -s tests` | 161 tests | `requirements.txt`; FFmpeg with `libmp3lame`, `libopus` and `libgsm` |

### Test classes

| Class | Tests | Behaviour in a fresh copy |
|---|---|---|
| Unit and small integration tests on generated data, with FFmpeg for codecs | 155 | Run |
| Needs a local feature list (`data/manifests/feature_names.json`) | 1 in `test_hybrid.py` | Skipped with a reason |
| Needs the WavLM files | 5 in `test_wavlm.py` | Skipped with a reason |

## What a full repetition needs

- All sources in [DATASETS.md](DATASETS.md), with your own accounts and licence acceptance.
- Python 3.12, a CPU (no GPU was used) and FFmpeg 9.1 with the codecs above.
- Patience: on a six-core Ryzen 5 7500F the WavLM extraction took 24 minutes and one CNN run 15 to 65 minutes. The study trained 154 final-test models.

Run all commands from the repository root. Most steps can be interrupted and resumed. Several tools **refuse to overwrite** sealed lists, locked selections and registries; this is intended.

### 1. Data

```
python -X utf8 tools/acquire_common_voice.py
python -X utf8 tools/acquire_alania.py --stage all
python -X utf8 tools/generate_mms.py pilot
python -X utf8 tools/text_groups.py
python -X utf8 tools/generate_mms.py select
python -X utf8 tools/generate_mms.py generate
python -X utf8 tools/verify_mms_tokenizer.py
python -X utf8 tools/acquire_alania.py --stage extend
python -X utf8 tools/text_groups.py
python -X utf8 tools/build_splits.py build
python -X utf8 tools/validate_splits.py --seal
```

### 2. Preprocessing, shortcut baseline and features

```
python -X utf8 tools/preprocess_dataset.py full
python -X utf8 tools/validate_preprocessing.py full
python -X utf8 tools/run_e01.py
python -X utf8 tools/extract_features.py full
python -X utf8 tools/validate_features.py full
python -X utf8 tools/extract_wavlm.py download
python -X utf8 tools/extract_wavlm.py extract
python -X utf8 tools/validate_wavlm.py embeddings
```

### 3. Clean training and validation

```
python -X utf8 tools/validate_svm.py data
python -X utf8 tools/train_svm.py baseline
python -X utf8 tools/train_svm.py sensitivity
python -X utf8 tools/evaluate_svm.py
python -X utf8 tools/train_cnn.py train --dataset A --seed 42     # also B, and seeds 43 and 44
python -X utf8 tools/evaluate_cnn.py score
python -X utf8 tools/evaluate_cnn.py report
python -X utf8 tools/train_hybrid.py layers                       # selects and locks the WavLM layer
python -X utf8 tools/train_hybrid.py train
python -X utf8 tools/evaluate_hybrid.py score
python -X utf8 tools/evaluate_hybrid.py report
```

### 4. Distortions and controlled experiments (E05, E07, E08, E09)

```
python -X utf8 tools/acquire_robustness.py
python -X utf8 tools/build_robustness.py plan
python -X utf8 tools/build_robustness.py build
python -X utf8 tools/validate_robustness.py robustness
python -X utf8 tools/filter_rooms.py pilot
python -X utf8 tools/filter_rooms.py build
python -X utf8 tools/build_arms.py audio lowpass                  # then classical and wavlm; repeat for
                                                                  # distorted, margin0, matched_raw, unmatched_raw
python -X utf8 tools/validate_phase6c.py snapshot
bash tools/run_phase6c.sh                                         # 108 models; can be restarted
python -X utf8 tools/evaluate_arms.py report
python -X utf8 tools/validate_phase6c.py models
```

### 5. Unseen generator

Create the clips as described in [DATASETS.md](DATASETS.md#xtts-v2), then:

```
python -X utf8 tools/preprocess_xtts.py
python -X utf8 tools/validate_xtts.py processed
python -X utf8 tools/build_leading_silence.py
```

### 6. Final test

```
python -X utf8 tools/final_arms.py audio
python -X utf8 tools/final_arms.py classical                      # all arms of configs/final_evaluation.yaml
python -X utf8 tools/final_arms.py wavlm
python -X utf8 tools/final_e01.py prepare
python -X utf8 tools/evaluate_final.py rehearse
python -X utf8 tools/validate_final.py before
python -X utf8 tools/validate_final.py freeze
python -X utf8 tools/evaluate_final.py score
python -X utf8 tools/evaluate_final.py report
python -X utf8 tools/validate_final.py after
python -X utf8 tools/plot_final.py
```

`docs/FINAL_EVALUATION_PROTOCOL.md` is part of the hashed files.

**Not tested:** this whole sequence was carried out step by step in the research project. It has not been repeated from a fresh copy of this repository.

## Fixed settings

| Item | Value |
|---|---|
| Main seed | 42; repeats 43 and 44 |
| Split seed and parameters | 42; 1 s and 10 character cells; Jaccard limit 0.7; at most 20 clips per speaker |
| Bootstrap | 10,000 draws, seed 42 (E09b: 2,000) |
| Codec, noise and room parameters | Derived from a hash of part, purpose and pair (`configs/robustness.yaml`) |
| XTTS seeds | Derived from a hash of model, revision, clip and attempt |
| Threads | 1 for features, 4 for MLP, 8 for CNN, 12 for WavLM, 4 for XTTS |

## Why exact reproduction may fail

- **Data access:** the exact Common Voice 28.0 archive is required. It may be replaced on the platform, as happened to 27.0.
- **Recording lists are not published**, because the Common Voice terms forbid re-sharing and speaker identification, and the lists would show which clips share a speaker. The project proposal had promised split identifiers; this is a deviation. With identical inputs, `build_splits.py` should produce the same lists: a second build in the project was byte-identical. Compare your files with `results/tables/split_manifest_hashes.json`. This was never tried on another computer.
- **Generated speech:** MMS and XTTS samples depend on library versions, processor and thread count. Different samples change the technical checks, the matching and all later steps.
- **Floating point:** neural training on another processor or thread count can give other weights. Small changes in the threshold can change the counts noticeably; the seed runs show how much.
- **FFmpeg:** another version or codec library can change the distorted audio.

If your lists or audio differ, compare conclusions and ranges, not single digits.

## Differences from the code used in the study

The public code is a cleaned copy. A comparison of the syntax trees (without docstrings) found no change in the algorithms or numerical settings. These points differ:

- Internal labels were removed from comments, docstrings, help texts and three label strings in reports.
- `report_inventory.py` writes only the CSV file; the part that filled an internal report was removed.
- `report_xtts.py` no longer writes a listening form.
- `train_arms.py` reads the published WavLM layer selection if no local one exists.
- `validate_final.py` reads the protocol from `docs/`.
- `generate_xtts.py` writes a neutral text into the local record of licence acceptance.
- `run_phase6c.sh` uses the active Python environment instead of a fixed path.
- Six tests use a published table, a temporary folder or a mock instead of local study files.
- One test sentence that also occurs in Common Voice was replaced by an invented one.
- Internal tools for hardware checks, an early pilot, listening pages and the archive manifest were left out.
