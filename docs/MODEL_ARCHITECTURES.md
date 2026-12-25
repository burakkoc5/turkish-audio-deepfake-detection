# Model architectures

Code in `src/models/`, settings in `configs/svm.yaml`, `configs/cnn.yaml` and `configs/hybrid.yaml`. Every model returns one raw score; higher means "more synthetic". **Scores are not probabilities** and cannot be compared between models.

## Names

| Name | Input | Classifier | Role |
|---|---|---|---|
| SVM-1 to SVM-8 | Classical feature groups F1 to F7; SVM-8 is F7 without energy columns | RBF-kernel SVM | Feature comparison |
| **SVM-7** | All 282 classical values (F7) | RBF-kernel SVM | Classical baseline |
| **CNN** | 80-band log-Mel spectrogram | Compact CNN | Neural baseline |
| M1, M2, M3 | Classical, WavLM, both | Logistic regression | Simple controls |
| M4 | Classical, 282 values | MLP | Ablation |
| **M5** | WavLM layer 3, 1,536 values | MLP | Main comparison model |
| **M6** | WavLM and classical, 1,818 values | The same MLP design | Proposed hybrid |

![System overview](../results/figures/paper_fig1_pipeline.png)

## SVM

Standardised inputs, RBF kernel k(x, x') = exp(-γ‖x - x'‖²), C = 1, γ = 1/d for standardised data (1/282 for SVM-7). These values were fixed in advance; nine other settings were tested only as a sensitivity check.

## CNN

![CNN](../results/figures/cnn_architecture.png)

- Four blocks with 16, 32, 64 and 128 channels: 3 × 3 convolution, masked batch normalisation, ReLU, 2 × 2 max pooling.
- Masked global average pooling, dropout 0.3, one linear output. 97,521 parameters.
- Clips keep their own length. The frame mask keeps padding out of normalisation and pooling.

## WavLM representation

WavLM Base+ is frozen and used only as a feature extractor. Mean and standard deviation over time of Transformer layer 3 give 1,536 values. Layer 3 was selected among 3, 6, 9 and 12 by the validation loss of a linear probe (0.0028 against 0.0129 for layer 6). Clips are processed one at a time, because padding changes the embeddings. Details: [WAVLM_REPRESENTATIONS.md](WAVLM_REPRESENTATIONS.md).

## MLP and hybrid fusion

![Hybrid MLP](../results/figures/hybrid_architecture.png)

- Early fusion: u = [z_WavLM ; z_classical], 1,536 + 282 = 1,818 values. Every column is standardised with training statistics; there is no block weighting.
- Hidden layers of 128 and 32 units, ReLU, dropout 0.3 and 0.2, one output.
- 200,897 weights for M5 and 236,993 for M6. Only the input layer differs, so the comparison tests what the classical values add.

## Training of the neural models

| Setting | MLP | CNN |
|---|---|---|
| Loss | Binary cross-entropy | Binary cross-entropy |
| Optimiser | AdamW, learning rate 0.001, weight decay 0.0001 | same |
| Batch size | 64 | 32 |
| Epochs, patience | at most 40, 6 | at most 25, 5 |
| Gradient clipping | norm 5 | norm 5 |
| Checkpoint | lowest loss on common validation clips | same |
| Seeds | 42 (main), 43, 44 | 42 (main), 43, 44; only 42 for E08 and E09 |

## Decision threshold

The frozen threshold is the equal-error point on the common **validation** clips for the same training condition. A clip is called synthetic if its score is at or above it. The threshold is never changed on test data. All 154 evaluated models with both thresholds: `results/tables/final_model_inventory.csv`.

## Scoring a file

After training, `src/models/inference.py` runs the whole chain on one recording:

```python
import sys
sys.path.insert(0, "src")
from models.inference import Detector

detector = Detector(["artifacts/models/phase6c/E05_M5_A_seed42.pt"])
print(detector.classify("recording.wav"))
```

**Trained models are not distributed.** The detectors are research prototypes and must not be used to judge real recordings, see the limitations in the [README](../README.md).
