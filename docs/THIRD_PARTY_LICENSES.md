# Third-party datasets, models and licences

**The MIT licence in [LICENSE](../LICENSE) covers only the project's own source code** (`src/`, `tools/`, `scripts/`, `tests/`, `configs/`). It gives no rights to any dataset, model, recording or publication named here. None of them is included in this repository.

This is a summary written by the project, not legal advice. Read the original terms before use. Status: December 2026.

## Datasets and models

| Material | Licence | What it means here |
|---|---|---|
| Common Voice 28.0, Turkish | CC0 1.0, plus the terms of the Mozilla Data Collective | Account and acceptance needed. No identification of speakers, no voice cloning, no re-hosting |
| Alania v1.3, `cc-by` part | CC BY 4.0; its FineWeb-2 texts are under ODC-By 1.0 and the Common Crawl terms | Credit PatientDesk AI, link the licence, state changes |
| MMS-TTS Turkish (`facebook/mms-tts-tur`) | CC BY-NC 4.0 | Non-commercial use only. The card does not settle the status of generated audio |
| XTTS-v2 (`coqui/XTTS-v2`) | Coqui Public Model License 1.0.0 | Non-commercial use of the model **and its outputs**. You must agree to the terms yourself. Anyone who receives the model or outputs must also receive the terms |
| WavLM Base+ (`microsoft/wavlm-base-plus`) | The model card points to CC BY-SA 3.0; the original code repository uses MIT | The project follows the stricter reading: attribution, no redistribution of weights |
| SLR28 RIRS_NOISES | Apache 2.0, as stated on the page for the whole package | Keep the notices if you redistribute |
| DEMAND | The Zenodo record says CC BY 4.0, its description mentions CC BY-SA 3.0 | Unclear. Credit J. Thiemann, N. Ito and E. Vincent; if you share derived audio, clarify this first |

**Consequence:** the study can be repeated for non-commercial research. A commercial use would at least need other generators than MMS-TTS and XTTS-v2, and a new licence check.

## Software used at run time

Nothing here is copied into the repository; pip installs the packages. Exact versions: `requirements.txt` and `requirements-xtts.txt`.

| Package | Licence |
|---|---|
| NumPy, SciPy, scikit-learn, NetworkX, joblib, psutil, soundfile | BSD 3-Clause (NumPy and SciPy bundle parts under other permissive licences) |
| PyTorch | BSD-style, with bundled parts under other permissive licences |
| Transformers, PyArrow | Apache 2.0 |
| Matplotlib | Matplotlib licence, based on the PSF licence |
| PyYAML | MIT |
| coqui-tts (separate environment, XTTS only) | MPL 2.0 |
| FFmpeg (separate program) | LGPL or GPL, depending on the build. The project calls it with `libmp3lame`, `libopus` and `libgsm` |

`tools/verify_mms_tokenizer.py` downloads two source files of Meta and of the VITS project at fixed commits and runs a small part of them unchanged. They are not included. `tests/fixtures/mms_reference_ids.json` holds token numbers of nine short words computed with that code.

## Results, figures and paper

- `results/` contains aggregate measurements and figures made by this project. No recording, sentence, speaker ID or score of a single recording is included.
- `paper/` contains the author's course report. Text and figures are © 2026 Burak Koç and are **not** under the MIT licence. Please cite them if you use them.

## Required attributions

- **Common Voice:** R. Ardila et al., LREC 2020.
- **Alania:** Alania Turkish Synthetic Speech by PatientDesk AI (https://huggingface.co/datasets/cloud0day3/alania-synthetic-speech-tr), licensed under CC BY 4.0. The project selected clips, added an MP3 step, resampled, trimmed and scaled them.
- **MMS-TTS:** V. Pratap et al., JMLR 25(97), 2024.
- **XTTS-v2:** speech generated with XTTS-v2 by Coqui, used under the Coqui Public Model License 1.0.0 for non-commercial research. E. Casanova et al., Interspeech 2024.
- **WavLM:** S. Chen et al., IEEE JSTSP 16(6), 2022.
- **SLR28:** T. Ko et al., ICASSP 2017. **DEMAND:** J. Thiemann, N. Ito and E. Vincent, 2013.
