# Datasets and external material

This repository contains **no audio, no model weights and no recording lists**. Every source must be obtained from its official provider, under its own terms. Licences are summarised in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md); the sources were checked in December 2026.

## Overview

| Source | Role | Version used | Account or acceptance |
|---|---|---|---|
| [Common Voice Scripted Speech, Turkish](https://mozilladatacollective.com/datasets/cmxnvw4ra00cp06mnuu2euox1) | Genuine speech | 28.0 (`cv-corpus-28.0-2026-12-04`) | Account and acceptance of the terms; age 18 or above |
| [Alania Turkish Synthetic Speech](https://huggingface.co/datasets/cloud0day3/alania-synthetic-speech-tr) | Known generator (VoxCPM2) | v1.3, `cc-by` part, revision `4a29ebb0` | None |
| [MMS-TTS Turkish](https://huggingface.co/facebook/mms-tts-tur) | Known generator in set A, unseen in set B | revision `7e364479` | None; non-commercial licence |
| [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | Unseen generator, final test only | revision `6c2b0d75` | You must read and accept the CPML yourself |
| [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) | Frozen feature extractor | revision `4c66d480` | None |
| [SLR28 RIRS_NOISES](https://www.openslr.org/28/) | Training noise, simulated rooms, measured test rooms | one archive, 1.31 GB | None |
| [DEMAND](https://doi.org/10.5281/zenodo.1227121) | Test noise | 16 kHz files, 17 environments | None |

Full revisions and file hashes are in `configs/` and in the download tools, which refuse files that do not match.

## Directory layout

The tools create everything except the Common Voice archive. All of it is ignored by Git.

```
data/
  raw/common_voice/                  put the Common Voice .tar.gz here
    cv-corpus-28.0-2026-12-04/tr/    extracted by the tool
  raw/alania/clips/                  selected FLAC clips
  raw/mms/                           generated 16 kHz WAV clips and log
  raw/xtts/                          generated 24 kHz WAV clips and log
  raw/robustness/                    archives/, slr28/, demand/
  manifests/                         clip lists, splits and plans (never publish)
  interim/  processed/  features/    derived audio and feature caches
artifacts/
  models/                            downloaded and trained models
  predictions/                       one score per recording (never publish)
reports/                             tables and figures written by the tools
```

## Common Voice 28.0, Turkish

1. Create an account at the Mozilla Data Collective, open the dataset page above and accept its terms.
2. Download `common-voice-scripted-speech-28-0-turkis-0ab73e65.tar.gz` (2.79 GB) by hand into `data/raw/common_voice/`. SHA-256: `e0ab6f6356bb4f85534b5815c2fa798e327b8e5dbf912a6a785de6ad77c82eb8`.
3. Run `python -X utf8 tools/acquire_common_voice.py`. It checks every archive member, extracts the corpus, compares it with the datasheet and writes a local list of validated clips.

- **Content:** 126,887 clips, 1,855 speakers, MP3. The study used validated clips only.
- **Licence:** CC0 1.0, with conditions of the platform: do not try to identify speakers, do not clone or imitate their voices, do not re-host or re-share the dataset.
- **Attribution:** Ardila et al., "Common Voice: A Massively-Multilingual Speech Corpus", LREC 2020.
- **Risk for reproduction:** version 27.0 was removed from the platform when 28.0 appeared. The same may happen to 28.0.

## Alania Turkish Synthetic Speech v1.3

`python -X utf8 tools/acquire_alania.py --stage all` reads the pinned revision, selects 10,000 candidates with seed 42 and downloads only the needed row groups. After the MMS texts exist, `--stage extend` adds 1,100 clips. About 5.8 GB were transferred in total.

- **Content:** FLAC, 48 kHz, mono; 2,752 designed voices; produced with VoxCPM2. Only the `cc-by` configuration and the clean `audio` column are used.
- **Publisher processing:** edge silence of 0.1 s, active level of -20 dBFS and a filter against a 7-12 kHz artefact. These are possible shortcuts, see [EXPERIMENTS.md](EXPERIMENTS.md).
- **Attribution:** Alania Turkish Synthetic Speech by PatientDesk AI (https://huggingface.co/datasets/cloud0day3/alania-synthetic-speech-tr), licensed under CC BY 4.0. State any changes you make.

## MMS-TTS Turkish

`tools/generate_mms.py` runs in three stages: `pilot` downloads the pinned model and synthesises 20 fixed sentences, `select` chooses 2,000 Common Voice sentences, `generate` produces the clips.

- **Content:** one voice, 16 kHz. 1,991 of 2,000 clips passed the technical checks.
- **Token IDs:** the Transformers tokenizer call drops a blank token around some letters. The project builds the sequence as in Meta's original code; `tools/verify_mms_tokenizer.py` checks this.
- **Licence:** CC BY-NC 4.0, so non-commercial use only. The model card does not say how it applies to generated audio; this project does not share any.
- **Attribution:** Pratap et al., "Scaling Speech Technology to 1,000+ Languages", JMLR 25(97), 2024.

## XTTS-v2

**Read the [Coqui Public Model License 1.0.0](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt) first.** It allows non-commercial use only, and this covers the generated audio too. The download command refuses to start without `--licence-accepted-by-user`. Set this flag only if *you* accept the terms; no tool accepts them for you.

XTTS needs its own environment, because its dependencies differ from the main one:

```
python -m venv .venv-xtts
.venv-xtts/Scripts/python -m pip install -r requirements-xtts.txt      # Windows; bin/python on Linux
.venv-xtts/Scripts/python -X utf8 tools/generate_xtts.py pilot-plan
.venv-xtts/Scripts/python -X utf8 tools/generate_xtts.py download --licence-accepted-by-user
.venv-xtts/Scripts/python -X utf8 tools/generate_xtts.py pilot
.venv-xtts/Scripts/python -X utf8 tools/generate_xtts.py generate
```

- **FFmpeg libraries:** on Windows, TorchCodec needs the shared FFmpeg 9.1 build. Unpack its `bin` folder to `.venv-xtts/ffmpeg-shared/bin`.
- **Content:** 400 clips, 24 kHz, one per Alania clip of the common test set, with the same text and genuine partner.
- **Reference voices:** 229 designed Alania voices that never occur in training or validation. **No real person was cloned.**
- **Pilot gate:** listen to the pilot clips before `generate`. `production_approved` in `configs/xtts_generation.yaml` is `true` because this was done in the study; set it to `false` in a new study until you have checked your own pilot.
- **Attribution:** Casanova et al., "XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model", Interspeech 2024.

## WavLM Base+

`python -X utf8 tools/extract_wavlm.py download` fetches the pinned files to `artifacts/models/wavlm-base-plus/` and checks their hashes. No code from the model repository is run. Attribution: Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", IEEE JSTSP 16(6), 2022. Details: [WAVLM_REPRESENTATIONS.md](WAVLM_REPRESENTATIONS.md).

## SLR28 and DEMAND

`python -X utf8 tools/acquire_robustness.py` downloads both. **It has no options and starts at once.** Published DEMAND checksums are verified; SLR28 publishes none, so its size is checked.

| Part | Noise | Rooms |
|---|---|---|
| Training and validation | 843 SLR28 point-source noises (from MUSAN), different files per part | SLR28 simulated responses, different files per part |
| Final test | DEMAND, first channel, 17 environments | 246 measured responses from SLR28 (AIR, RWCP, REVERB 2014) |

Left out: 41 anechoic responses and the RWCP type 4 group, which boosts frequencies below 60 Hz. Attribution: Ko et al., ICASSP 2017 (SLR28); Thiemann, Ito and Vincent, Proc. Meetings on Acoustics 19, 2013 (DEMAND).

## Resulting sets

| Part | Set | Common Voice | Alania | MMS |
|---|---|---|---|---|
| Training | A | 4,000 | 3,000 | 1,000 |
| | B | 4,000 | 4,000 | - |
| Validation | A | 500 | 400 | 100 |
| | B | 500 | 500 | - |
| Test | A | 500 | 400 | 100 |
| | B | 500 | 500 | - |

- Sets A and B share all genuine clips. B replaces each MMS clip by an Alania clip, so MMS is unseen for models trained on B. **Do not add the sets together.**
- The **common** subset (400 genuine, 400 Alania clips in validation and test) is identical for A and B.
- Speaker and voice counts: `results/tables/split_summary.csv`.

## Why no recording lists are published

The Common Voice terms forbid re-sharing the dataset and identifying speakers. Recording names and speaker groupings are therefore not published. Instead the repository gives the complete split algorithm, its seed, parameters and counts, and SHA-256 values of the original lists. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
