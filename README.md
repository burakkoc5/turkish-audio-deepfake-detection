# Turkish Audio Deepfake Detection

**Evaluating Turkish audio deepfake detection under unseen generators and channel conditions using classical speech features, CNNs and frozen WavLM representations.**

A detector can rank recordings almost perfectly and still make unreliable decisions. This project compares four detectors of synthetic Turkish speech on the same controlled data and asks what remains of a high score when the speech generator or the telephone channel changes.

> **Key finding.** Under simulated GSM coding, the WavLM-based classifier achieved a ROC-AUC of 0.9978 while missing 157 of 400 synthetic recordings at a validation-frozen threshold.
> <sub>Scope: Dataset A, augmented training, seed 42.</sub>

## System architecture

![System architecture](results/figures/paper_fig1_pipeline.png)

*Orange: features computed by the project's own code. Green: learned representations. M5 and M6 share the classifier design; M6 adds 282 classical values.*

This is a master's course project (CS568 Speech Processing, TED University). The [report](paper/main.pdf) is not a peer-reviewed publication.

**Contents:** [Architecture](#system-architecture) · [Motivation](#motivation) · [Research questions](#research-questions) · [Key findings](#key-findings) · [Datasets](#datasets) · [Signal processing](#signal-processing-pipeline) · [Models](#detection-models) · [Design](#experimental-design) · [Results](#main-results) · [Installation](#installation) · [Reproducibility](#reproducibility) · [Limitations](#limitations) · [Ethics](#ethical-considerations) · [Licences](#third-party-datasets-and-licenses)

## Motivation

Cloned voices are used in telephone fraud. A detector that should help there receives speech from an unknown synthesis system, through a telephone codec, often with noise or room echo. It must also decide about a single call, so a good ranking is not enough. Published detectors often perform well on familiar benchmarks and much worse elsewhere, and scores can rest on recording shortcuts such as the length of the initial silence. Turkish has received little attention.

## Research questions

1. Can differences in text, speaker identity or recording conditions explain part of the apparent detection performance?
2. How does performance change when synthetic speech comes from a generator never used for training or model selection?
3. Does adding classical acoustic information to learned speech representations improve robustness under unseen codecs and noise?

## Key findings

- **High AUC does not mean safe decisions.** The threshold chosen on validation data does not transfer to GSM. The same happens with the unseen XTTS-v2 generator: AUC stays at 0.989 or above, but 17 to 84 of 400 clips are missed (sets A and B, clean and augmented training).
- **The hybrid model was not shown to be better.** The primary hypothesis, that M6 (WavLM and classical features) has a higher mean AUC than M5 (WavLM only) under unseen codecs and noise, is **not supported**: difference -0.0008, 95% CI [-0.0018, +0.00005]. This does not prove that both are equal.
- **M6 was better in measured rooms** (AUC 0.997 against 0.986). This is a secondary finding that needs confirmation.
- **Recording shortcuts matter.** Seven simple recording measurements separate the classes with an AUC of 0.94-0.99 before preprocessing and still 0.86-0.87 after it.
- **Known generator:** all four detectors reach an AUC of at least 0.9998. This easy test cannot tell them apart.

## Datasets

| Source | Role |
|---|---|
| Common Voice 28.0, Turkish | Genuine speech |
| Alania v1.3 (VoxCPM2) | Synthetic, known generator |
| MMS-TTS Turkish | Synthetic; seen in training set A, unseen in set B |
| XTTS-v2 | Synthetic, unseen by every model |
| SLR28, DEMAND | Noise and room responses |

Each training set has 4,000 genuine and 4,000 synthetic clips. Speakers, designed voices and similar sentences never cross parts, except for the single MMS voice. **No dataset, audio, model weight or recording list is included here.** Access, versions and terms: [docs/DATASETS.md](docs/DATASETS.md).

## Signal processing pipeline

1. **Preprocessing:** mono, 16 kHz, edge silence of at most 0.1 s, active speech level near -20 dBFS.
2. **Own STFT:** 25 ms periodic Hann window, 10 ms hop, 512-point FFT.
3. **Own features:** MFCC and LFCC with first and second derivatives, order-16 LPC by Levinson-Durbin recursion, LPC residual statistics, 80-band log-Mel spectrogram.
4. **Pooling:** mean and standard deviation over time give 282 classical values.
5. **Learned representation:** frozen WavLM Base+, layer 3, pooled in the same way to 1,536 values.

The project's feature code was compared with independent references on 150 training clips. Equations and validation: [docs/FEATURE_EXTRACTION.md](docs/FEATURE_EXTRACTION.md).

## Detection models

| Model | Input | Classifier |
|---|---|---|
| **SVM-7**, classical baseline | 282 classical values | RBF-kernel SVM |
| **CNN**, neural baseline | Log-Mel spectrogram | 4 convolution blocks, 97,521 parameters |
| **M5** | 1,536 WavLM values | MLP 128-32-1 |
| **M6**, proposed hybrid | 1,536 + 282 = 1,818 values | Same MLP design |

Ablations (SVM-1 to SVM-8, M1 to M4) and training settings: [docs/MODEL_ARCHITECTURES.md](docs/MODEL_ARCHITECTURES.md).

## Experimental design

- **Training conditions:** clean, or clean plus one distorted copy per clip (MP3, Opus, noise, simulated rooms).
- **Held-out channels:** G.711 A-law, GSM 06.10, DEMAND noise at 5-20 dB and 246 measured room responses.
- **Decisions:** at the equal-error threshold of the validation clips, frozen before testing.
- **Statistics:** paired cluster bootstrap over speakers and voices, 10,000 draws; one primary hypothesis; Holm correction in three secondary families.
- **Protocol:** [fixed before the first final test score](docs/FINAL_EVALUATION_PROTOCOL.md), but after validation results were known. It is not an independent preregistration.

All experiments, including the shortcut controls: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Main results

Augmented training, set A, seed 42. Cells show **ROC-AUC / missed synthetic clips**; 400 genuine and 400 synthetic clips per condition, frozen threshold.

| Test condition | SVM-7 | CNN | M5 (WavLM) | M6 (hybrid) |
|---|---|---|---|---|
| Alania, known generator | 0.9999 / 0 | 1.0000 / 0 | 0.9999 / 0 | 1.0000 / 0 |
| XTTS-v2, unseen generator | 0.9912 / 62 | 0.9971 / 47 | 0.9976 / 28 | 0.9989 / 21 |
| G.711 A-law | 0.6198 / 400 | 0.9921 / 126 | 0.9998 / 14 | 0.9995 / 20 |
| **GSM 06.10** | 0.5782 / 400 | 0.9676 / 346 | **0.9978 / 157** | 0.9961 / 159 |
| DEMAND noise | 0.9646 / 3 | 0.9776 / 3 | 0.9975 / 14 | 0.9971 / 5 |
| Measured rooms | 0.9763 / 62 | 0.9950 / 21 | 0.9860 / 45 | 0.9969 / 40 |

In noise, SVM-7 and the CNN also flag 153 and 173 of 400 genuine clips. False alarms, EER, set B, other seeds and all intervals: [docs/RESULTS.md](docs/RESULTS.md).

<p align="center">
  <img src="results/figures/paper_fig2_threshold.png" width="49%" alt="ROC-AUC and share of missed clips per test condition for four detectors">
  <img src="results/figures/paper_fig3_m6_m5.png" width="49%" alt="AUC difference between M6 and M5 with 95 percent intervals">
</p>

*Left: ranking stays high while missed clips rise. Right: AUC(M6) - AUC(M5); the primary interval includes zero.*

## Installation

Python 3.12 on Windows or Linux, CPU only. The study ran on Windows 11; Linux was not tested. The pinned PyTorch CPU build is not available for macOS.

```
git clone https://github.com/burakkoc5/turkish-audio-deepfake-detection.git
cd turkish-audio-deepfake-detection
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

[FFmpeg](https://ffmpeg.org/) with `libmp3lame`, `libopus` and `libgsm` is needed for codec steps and codec tests. It must be on the path; on Windows an installation made with winget is also found.

Check the installation without any dataset:

```
python -X utf8 scripts/smoke_test.py
python -X utf8 scripts/verify_results.py
python -X utf8 -m unittest discover -s tests
```

## Dataset preparation

Read [docs/DATASETS.md](docs/DATASETS.md) first: Common Voice needs an account, and the XTTS-v2 licence must be accepted by you. After the sources are in place:

```
python -X utf8 tools/build_splits.py build
python -X utf8 tools/validate_splits.py --seal
python -X utf8 tools/preprocess_dataset.py full
```

The complete order of all commands is in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Feature extraction

```
python -X utf8 tools/extract_features.py full       # classical vectors and log-Mel spectrograms
python -X utf8 tools/extract_wavlm.py download      # pinned WavLM files
python -X utf8 tools/extract_wavlm.py extract
```

## Training

```
python -X utf8 tools/train_svm.py baseline
python -X utf8 tools/train_cnn.py train --dataset A --seed 42
python -X utf8 tools/train_hybrid.py layers
python -X utf8 tools/train_hybrid.py train
bash tools/run_phase6c.sh                           # augmented training and controlled experiments
```

## Evaluation

```
python -X utf8 tools/evaluate_final.py score
python -X utf8 tools/evaluate_final.py report
```

`score` runs only after `validate_final.py before` has passed and `validate_final.py freeze` has recorded the hashes. This keeps the test set out of all choices.

## Reproducibility

- Seeds, revisions, file hashes and settings are fixed in `configs/` and in the tools.
- The published tables can be checked without data; 12 result figures can be redrawn from them.
- **An exact repetition is not guaranteed.** Clip and split identifiers are not published, because the Common Voice terms forbid re-sharing the dataset and identifying speakers, the dataset version may disappear, and generated speech and training depend on software and hardware. Details: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository structure

```
src/        library code
  audio_prep/   preprocessing, MP3 history, codecs, noise, rooms
  features/     STFT, filter banks, MFCC, LFCC, LPC, pooling; wavlm/ for the encoder
  models/       SVM, logistic regression, CNN, MLP, metrics, bootstrap, inference
tools/      command-line steps: data, splits, features, training, evaluation, checks
scripts/    checks and plots that need no dataset
configs/    all settings
tests/      161 tests; most need no external data
docs/       datasets, features, models, experiments, results, licences
results/    aggregate tables and figures
paper/      report (PDF and LaTeX source)
```

`tools/` writes to `data/`, `artifacts/` and `reports/`. Git ignores these folders; the published `results/` never change.

## Limitations

- **One source of genuine speech.** Class and source cannot be fully separated.
- **XTTS reference voices come from VoxCPM2**, the generator behind Alania, so the unseen-generator test may be too easy. It used clean audio only.
- **Simulated channels.** Codecs ran in software; no real call was recorded.
- **MMS has a single voice** and 100 test clips. When it is unseen in training and also GSM-coded, M5 misses 98 and M6 all 100 clips ([docs/RESULTS.md](docs/RESULTS.md)).
- **Augmentation doubles the training clips**, so its effect is not isolated.
- **Only 16 distorted clips were listened to**, by one person and without ratings. No problems were noticed.
- **Decisions vary between seeds**, most of all for the CNN.

## Ethical considerations

- **Not for real decisions.** No detector here is ready to judge a real recording or person. A wrong "genuine" can support fraud, and a wrong "synthetic" can discredit a real speaker.
- **No real person was cloned.** All cloning references are designed synthetic voices.
- **Speaker privacy:** do not try to identify Common Voice speakers or publish recording lists. This repository contains none.
- **No synthetic audio is distributed**, and the generation tools are included only for research on detection.

## Third-party datasets and licenses

The project's source code is under the [MIT License](LICENSE). This licence does **not** cover datasets, models, generated audio, the paper or other third-party material. MMS-TTS and XTTS-v2 allow **non-commercial use only**; for XTTS-v2 this includes its outputs. Overview and attributions: [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md).

## References

The [report](paper/main.pdf) contains the full list of 27 references. Most important here:

- R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," LREC, 2020.
- E. Casanova et al., "XTTS: A massively multilingual zero-shot text-to-speech model," Interspeech, 2024.
- S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," IEEE JSTSP, 2022.
- T. Ko et al., "A study on data augmentation of reverberant speech for robust speech recognition," ICASSP, 2017.
- N. Müller et al., "Speech is silver, silence is golden: What do ASVspoof-trained models really learn?," ASVspoof Workshop, 2021.
- N. M. Müller et al., "Does audio deepfake detection generalize?," Interspeech, 2022.
- V. Pratap et al., "Scaling speech technology to 1,000+ languages," JMLR, 2024.
- M. Sahidullah, T. Kinnunen and C. Hanilçi, "A comparison of features for synthetic speech detection," Interspeech, 2015.
- J. Thiemann, N. Ito and E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)," Proc. Meetings on Acoustics, 2013.

## Author

**Burak Koç**, Department of Computer Engineering, TED University, Ankara, Türkiye
