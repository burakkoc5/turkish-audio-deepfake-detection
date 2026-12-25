# WavLM representations

Version 1.0.0 · settings in `configs/wavlm.yaml` · code in `src/features/wavlm/`

Each processed clip becomes four embeddings of 1,536 values, one per chosen Transformer layer. The encoder is frozen. No classifier, scaler or layer choice is part of this step.

## 1. Self-supervised speech representation

A self-supervised model learns from audio without transcripts or labels. Parts of the input are hidden and the model predicts a target derived from the audio itself. Its internal activations can then serve as features for another task.

WavLM follows the HuBERT approach: it predicts discrete cluster labels of masked frames. It adds two ideas: a gated relative position bias in the attention, and training on artificially overlapped utterances, where the model must still predict the content of the main speaker ([Chen et al., 2021](https://arxiv.org/abs/2110.13900)).

According to the model card, Base Plus was trained on about 94,000 hours of Libri-Light, GigaSpeech and VoxPopuli. The card calls it an English model that should perform well only in English. Our clips are Turkish.

## 2. Model

| Property | Value |
|---|---|
| Source | `microsoft/wavlm-base-plus`, revision `4c66d4806a428f2e922ccfa1a962776e232d487b` |
| Weights | `pytorch_model.bin`, 377.6 MB, SHA-256 `3bb273a6…92fe51`, equal to the value published by the hub |
| Implementation | `transformers` 5.27.1 `WavLMModel`. No code from the model repository is run |
| Parameters | 94,381,936 |
| Convolutional encoder | 7 layers of 512 channels, kernels 10, 3, 3, 3, 3, 2, 2, strides 5, 2, 2, 2, 2, 2, 2 |
| Transformer | 12 layers, 768 hidden values, 12 heads, 3,072 feed-forward values |
| Input | 16 kHz mono waveform |

**Licence.** The hub entry has no licence tag. The card links to the licence of `microsoft/UniSpeech`, which is Creative Commons Attribution-ShareAlike 3.0 Unported. The original code repository, `microsoft/unilm`, uses the MIT licence. We follow the card, the stricter reading: give attribution, and do not redistribute the weights.

`tools/validate_wavlm.py model` writes a machine-readable record to `reports/wavlm_model.json`.

## 3. Processing chain

1. **Input:** processed audio of version 1.0.0 (16 kHz, mono, float32).
2. **Official feature extractor:** `do_normalize` is false for this model, so the samples stay exactly as they are. We checked this and add no normalisation of our own.
3. **Convolutional feature encoder:** turns the waveform into one vector per 20 ms. Each vector sees 400 samples (25 ms), and the step is 320 samples.
4. **Projection:** 512 to 768 values. A convolution over neighbouring frames adds position information.
5. **Transformer:** 12 layers. Every frame can attend to the whole clip.
6. **Pooling:** temporal mean and population standard deviation of layers 3, 6, 9 and 12.

A clip of N samples gives floor((N - 400) / 320) + 1 frames.

### Frozen encoder

- The model runs in evaluation mode without gradients, in float32 on the CPU.
- Dropout, layer dropping and time masking are active only in training mode, so none of them applies.
- A hash over all weights is equal before and after the extraction.

Freezing keeps the number of trained parameters small and lets every experiment share one stored set of embeddings. It also means that the features are not adapted to Turkish or to synthetic speech.

### Layer numbering

`hidden_states` has 13 entries:

| Index | Content |
|---|---|
| 0 | Input of Transformer layer 1: projected convolution output plus position information, after layer normalisation |
| k = 1 ... 12 | Output of Transformer layer k |

We compared every entry with the tensors captured inside the model; all 13 match. Layers 3, 6, 9 and 12 therefore use indices 3, 6, 9 and 12. All four come from a single forward pass.

The four candidates were fixed in advance, with layer 12 as the reference. A later step selected layer 3 on the common validation set, without MMS or test results (`results/tables/wavlm_layer_selection.json`).

### Pooling

For frames h_t, t = 1 ... T, in one layer:

- μ = (1 / T) Σ_t h_t
- σ = sqrt((1 / T) Σ_t (h_t - μ)²)
- embedding = [μ, σ], 768 + 768 = 1,536 values

The statistics are computed in float64 and stored as float32. Pooling discards the order of the frames. Edge frames, including the kept 100 ms margins, are part of the statistics.

## 4. Padding

**Padding changes the embeddings, even with the correct attention mask.** The first convolution is followed by a group normalisation with one group per channel. Its mean and variance cover the whole time axis, including padded zeros. The attention mask acts only later, in the Transformer.

We compared nine training clips, processed alone, with the same clips inside batches of four. Padded frames were always left out of the pooling. The table shows the largest relative L2 difference from the clip processed alone:

| Batch | Layer 3 | Layer 6 | Layer 9 | Layer 12 |
|---|---|---|---|---|
| Repeated alone | 0 | 0 | 0 | 0 |
| Equal lengths, no padding | 3e-7 | 3e-7 | 3e-7 | 1e-6 |
| With shorter clips (this clip is not padded) | 3e-7 | 3e-7 | 3e-7 | 1e-6 |
| **With longer clips, attention mask** | **0.361** | **0.114** | **0.081** | **0.061** |
| With longer clips, pooling mask only | 0.174 | 0.090 | 0.120 | 0.097 |
| With longer clips, first normalisation limited to valid frames | 5e-7 | 5e-7 | 8e-7 | 1e-6 |
| *Scale: different clips of the same source, median* | 0.281 | 0.264 | 0.271 | 0.239 |

- With padding, layer 3 can move further than the median distance between two different clips.
- Limiting the first normalisation to valid frames removes the difference. This identifies the cause. The change was used only in this study, because it modifies the official model.
- **Methodological finding:** for this model, an attention mask and masked pooling do not make padded batches equivalent to single clips. The evidence is a pilot of nine clips; the cause was confirmed separately.
- **Decision:** every clip is processed alone. Dataset extraction and single-file inference call the same function.

Full table with cosine similarity and absolute differences: `results/tables/wavlm_padding.csv`.

## 5. Storage

- One float32 array holds all clips: 10,100 × 4 × 1,536 values. Its rows follow `features_full.csv`, the same order as the classical feature matrix. The hybrid input is therefore the 1,536 values of one layer next to the 282 classical values, 1,818 in total.
- A log line per clip stores the audio hash, preprocessing version, model revision, model and feature extractor hashes, settings hash, code hash, pooling, dimension, type and one hash per layer.
- `data/manifests/wavlm_embeddings.csv` lists the same information per embedding.
- On a restart, stored rows are compared with their hashes. Finished clips are kept, damaged or missing clips are computed again, and other settings or code are refused.

Datasets A and B share the embeddings. Test clips are not listed and were not read.

## 6. CPU performance

Measured on a Ryzen 5 7500F (6 cores, 12 logical processors), one clip at a time:

| Threads | Real-time factor | Audio seconds per second |
|---|---|---|
| 4 | 0.090 | 11.1 |
| 6 | 0.060 | 16.8 |
| 8 | 0.049 | 20.4 |
| 12 (used) | 0.046 | 21.9 |

- The full extraction covered 9.21 hours of audio in 24.0 minutes, a real-time factor of 0.043. The estimate from 150 pilot clips was 22.9 minutes.
- Peak memory was 1,479 MB. The embeddings take 248.2 MB, the log 10.2 MB and the manifest 17.1 MB.
- Padded batches gave no meaningful gain in speed.

Speed varied by several percent between two benchmark runs.

## 7. Limitations

1. The model was pretrained on English. Its representations may describe Turkish less well.
2. WavLM was not trained to detect synthetic speech. Its features also carry speaker, content and channel information, so a classifier can still learn the data source.
3. Mean and standard deviation hide short, local artefacts.
4. The first normalisation uses the whole clip. An embedding therefore depends on the clip boundaries, and streaming use would need another design.
5. Values are bitwise repeatable with the same settings on this computer. Another thread count or batch layout changes them at the level of float32 rounding.
6. PCA figures are exploratory. Visible separation is neither classification performance nor evidence of generalisation.
