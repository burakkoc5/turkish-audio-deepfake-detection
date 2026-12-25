# Feature extraction

Version 1.0.0 · settings in `configs/features.yaml` · code in `src/features/`

The chain takes a waveform and its sampling rate. It never sees a label, source, speaker or file name. Input is the processed audio of version 1.0.0: 16 kHz, mono, float32. Computation uses float64.

Preprocessing is described in section 0. The learned representation has its own document, [WAVLM_REPRESENTATIONS.md](WAVLM_REPRESENTATIONS.md).

## Own code and library code

| Step | Own implementation | Library call |
|---|---|---|
| Framing, Hann window, zero padding, magnitude, power, axes | `stft.py` | - |
| FFT kernel | - | `numpy.fft.rfft` |
| Mel and linear scales, triangular filters, log energies | `filterbanks.py` | - |
| Orthonormal DCT-II, delta and delta-delta | `cepstrum.py` | - |
| Autocorrelation, Levinson-Durbin, residual, prediction statistics | `lpc.py` | - |
| Mean and standard deviation, group selection | `pipeline.py` | numpy arithmetic |
| **Validation only** | - | `scipy.signal.stft`, `scipy.fft.dct`, `scipy.signal.savgol_filter`, `scipy.linalg` solvers, `transformers.audio_utils.mel_filter_bank` |

The validation libraries are imported by `tests/test_features.py` and `tools/validate_features.py`, never by `src/features/`.

Symbols: N samples, T frames, L = 400 frame length, S = 160 shift, K = 512 FFT size, f_s = 16000 Hz.

## 0. Preprocessing before feature extraction

Code in `src/audio_prep/preprocess.py`, settings in `configs/preprocessing.yaml`. Every clip and every unknown recording goes through the same function, which receives audio and settings only.

1. **Decode and mix down:** mean of the channels.
2. **Resample to 16 kHz:** linear-phase Kaiser FIR, flat to 7.6 kHz, 80 dB stop-band attenuation.
3. **Find active speech:** level L(i) of 10 ms frames; a frame is active if L(i) ≥ T with T = min(max(L_max - 40, N + 10), L_max - 30) dB. N is the 10th percentile of the frame levels. Runs shorter than 30 ms are clicks unless they lie within 350 ms of accepted speech.
4. **Trim:** at most 0.1 s is kept before the first and after the last active frame. Pauses inside stay.
5. **Level:** gain g = min(-20 - A, -1 - P) dB, with active level A and peak P in dBFS. -20 dBFS is a target; the peak limit keeps some clips below it.
6. **Output:** mono, 16 kHz, float32.

**Dataset construction only:** each Alania, MMS and XTTS clip first receives the MP3 profile of its genuine partner (`src/audio_prep/codec_history.py`), because Common Voice is distributed as MP3. This step is never applied at inference.

## 1. Short-time Fourier transform

**Mathematical formulation**

- Frames: x_t[n] = x[tS + n], n = 0 ... L-1, with T = 1 + floor((N - L) / S)
- Periodic Hann window: w[n] = 0.5 - 0.5 cos(2πn / L)
- Transform: X[t, k] = Σ_n x_t[n] w[n] exp(-2πikn / K), k = 0 ... 256
- Magnitude: |X[t, k]|, not scaled
- Power: P[t, k] = |X[t, k]|² / Σ_n w[n]²
- Axes: f_k = k f_s / K, and the frame centre t_t = (tS + L/2) / f_s

**Parameters.** 25 ms frames, 10 ms shift, 512-point FFT, no centre padding.

**Dimensions.** N samples to T × 257 complex values. Bin spacing is 31.25 Hz. Zero padding from 400 to 512 samples interpolates the spectrum; it does not add resolution.

**Implementation details**

- The window is periodic (`fftbins=True` in SciPy), not symmetric.
- The FFT has no scaling factor. With this power scaling, white noise of variance v has the expected value v in every bin. P is one-sided without doubling.
- A last incomplete frame is dropped, so at most 159 samples (9.9 ms) are not analysed. Zero filling would create an artificial offset.
- A signal shorter than 400 samples is zero padded to one frame. No project clip is that short.

**Numerical stability.** Empty, non-mono and non-finite input raises an error. A zero signal gives a zero spectrum.

**Validation.** Seven synthetic signals: a 1000 Hz sinusoid, three sinusoids, a linear chirp, an impulse, white noise, zeros and a very short signal. The tests check peak frequencies, peak height, frame and bin counts, time alignment, Parseval's relation, a direct DFT without the FFT, and agreement with SciPy. SciPy was called with the same window, no boundary or padding, and its scaling was removed.

**Relevance.** All other spectral features start here. Vocoders can leave traces in fine spectral structure, but codecs and microphones also change it.

## 2. MFCC

**Mathematical formulation**

- Scale: mel(f) = 2595 log10(1 + f / 700), and f = 700 (10^(mel / 2595) - 1)
- Edges: 42 points, equally spaced in Mel from 0 to 8000 Hz
- Filter m with edges a < b < c: H_m(f) = max(0, min((f - a)/(b - a), (c - f)/(c - b)))
- Log energy: E[t, m] = ln(max(Σ_k H_m(f_k) P[t, k], 1e-10))
- DCT-II, M = 40: C[t, q] = s_q Σ_m E[t, m] cos(πq(2m + 1) / 2M), s_0 = √(1/M), otherwise √(2/M)
- Delta: d[t] = Σ_{n=1..2} n (C[t+n] - C[t-n]) / (2 Σ n²)
- Delta-delta: the delta of the delta

**Parameters.** 40 filters, 20 coefficients including C0, natural logarithm, half window 2 (5 frames, 50 ms).

**Dimensions.** T × 20 static, T × 20 delta, T × 20 delta-delta.

**Implementation details.** Filters have unit peak and no area normalisation. They are evaluated at the exact bin frequencies, not rounded to bins. There is no pre-emphasis or liftering. At the edges, the first and last frames are repeated. C0 is kept as its own column (`c00`).

**Numerical stability.** The floor 1e-10 corresponds to -100 dB and limits the logarithm. A filter without any FFT bin raises an error.

**Validation.** Filters against `transformers`, DCT against SciPy, delta against a Savitzky-Golay derivative, and the full chain against a reference built only from library parts.

**Relevance.** MFCC describe the spectral envelope with more detail at low frequencies. They are a standard baseline for speech.

## 3. LFCC

**Mathematical formulation.** Same as MFCC, except that the 42 edges are equally spaced in Hz.

**Parameters.** 40 filters. Every edge distance is 195.1 Hz. All other values are shared with MFCC in one configuration block.

**Dimensions.** Same as MFCC.

**Implementation details.** MFCC and LFCC call the same function. The frequency scale is the only difference.

**Numerical stability.** Same floor. The highest filters reach the floor more often than Mel filters because they are narrow and lie at the band limit (see *Known limits*).

**Validation.** Filters against `numpy.interp`; the rest as for MFCC.

**Relevance.** A linear scale keeps detail at high frequencies, where synthesis artefacts have been reported [Sahidullah et al., 2015]. The same region also carries codec and bandwidth differences.

## 4. LPC

**Mathematical formulation**

- Autocorrelation of the windowed frame: r[l] = Σ_n x_w[n] x_w[n + l], l = 0 ... 16
- Regularisation: r[0] ← r[0] (1 + 1e-9)
- Levinson-Durbin with a_0 = 1 and E_0 = r[0], for i = 1 ... 16:
  - k_i = -(r[i] + Σ_{j=1..i-1} a_j r[i-j]) / E_{i-1}
  - a_j ← a_j + k_i a_{i-j} for j < i, and a_i = k_i
  - E_i = E_{i-1} (1 - k_i²)
- Residual: e[n] = Σ_{i=0..16} a_i x_w[n - i], for n = 0 ... L + 15
- Prediction gain: 10 log10(Σ x_w² / Σ e²)

The sign convention is A(z) = 1 + Σ a_i z^-i, so the predictor is -Σ a_i x[n - i].

**Parameters.** Order 16, same frames and window as the STFT.

**Dimensions.** T × 16 coefficients, T × 16 reflection coefficients, T × 416 residual samples, and five statistics per frame:

| Statistic | Definition |
|---|---|
| `log_residual_energy` | ln(mean of e²) |
| `prediction_gain_db` | as above |
| `residual_kurtosis` | fourth central moment / variance², not reduced by 3 |
| `residual_crest_db` | 20 log10(max\|e\| / RMS of e) |
| `residual_zero_crossing_rate` | share of sign changes |

**Implementation details.** The recursion runs on all frames of a clip at once. The residual belongs to the windowed frame, so it keeps the window shape and includes the 16-sample tail. Its energy is close to the recursion error, but not equal, because the recursion uses the regularised r[0]:

- E_16 = aᵀ(R + δ r[0] I)a = Σ_n e[n]² + δ r[0] Σ_{i=0..16} a_i², with δ = 1e-9 and r[0] before regularisation

The two are equal only for δ = 0. On 150 training clips the difference is 1e-6 of E_16 in the median frame and 0.7% at the 99th percentile, but up to 44% in ill-conditioned frames, where E_16 is tiny and the coefficients are large. The statistics below use the energy of the actual residual, not E_16.

**Numerical stability**

- *Silence:* a frame with a mean square below 1e-8 (-80 dBFS) is not analysed and does not enter the LPC statistics.
- *Instability:* a frame with |k_i| ≥ 1 or E_i ≤ 0 is flagged, counted and left out.
- *Regularisation:* 1e-9 equals a white noise floor at -90 dB relative to the frame. It bounds the condition number of the Toeplitz matrix but leaves the envelope practically unchanged.

**Validation.** Direct Toeplitz solutions, recovery of a known second-order process, roots inside the unit circle, the identity between residual energy and recursion error (relative error below 1e-6), and the envelope scale against the power spectrum.

**Relevance.** LPC separates a vocal-tract-like envelope from an excitation-like residual. Synthetic speech may have a different residual structure. The residual also contains noise and codec error.

## 5. Log-Mel spectrogram

**Mathematical formulation.** G[t, m] = ln(max(Σ_k H_m(f_k) P[t, k], 1e-10)) with 80 Mel filters.

**Parameters.** 80 filters, 0-8000 Hz, same STFT.

**Dimensions.** T × 80, float32, variable length. T ranges from 98 to 700 in training and validation.

**Implementation details.** Nothing is padded, cropped or normalised. The CNN code does this.

**Numerical stability.** Same floor; the stored minimum is ln(1e-10) = -23.03. The lowest filters are about as narrow as one FFT bin, so they do not resolve more detail than the FFT.

**Validation.** Filters against `transformers`, full matrix on 150 training clips.

**Relevance.** Input of the CNN baseline.

## 6. Clip-level vector

**Formulation.** Mean and population standard deviation over frames. LPC statistics use valid frames only; cepstral statistics use all frames, including pauses.

| Group | Content | Size | Without energy columns |
|---|---|---|---|
| F1 | MFCC static | 40 | 38 |
| F2 | MFCC static, delta, delta-delta | 120 | 114 |
| F3 | LFCC static | 40 | 38 |
| F4 | LFCC static, delta, delta-delta | 120 | 114 |
| F5 | LPC a1-a16 | 32 | 32 |
| F6 | LPC residual and prediction statistics | 10 | 8 |
| F7 | F2 + F4 + F5 + F6 | 282 | 268 |

Only F7 is stored. `select_columns(names, group, exclude_energy)` returns the columns of a group. The energy-related columns are C0 in all its forms and the residual energy (14 columns). The order is in `results/tables/feature_dimensions.csv`.

LPC coefficients are averaged directly, as the proposal asks. The mean of stable polynomials is a summary and need not be a stable filter itself.

No scaling is applied. A scaler must be fitted on training clips by the classifier code.

## Known limits

- **The features can see recording shortcuts.** The clip-level vector includes edge silence and band limits, which E01 showed to differ between classes.
- **The log floor is reached unevenly.** Among audible frames of 200 training clips per source, at least one linear filter falls to the floor in 28% of Common Voice, 13% of Alania and 7% of MMS frames. For the 40 Mel filters it is 6%, 3% and 0.1%. MFCC against LFCC (E02) should therefore be read together with E07.
- **The resampler ends at 7.6 kHz.** Filters above this mostly describe the transition band.
- **Ill-conditioned LPC frames.** The condition number reaches 1.4e10 on the pilot clips. In such frames tiny changes of the audio can move a coefficient by up to 0.24. The implementation stays within its validation limits and was not changed.
- **LPC order 16** is a common choice for 16 kHz. It was set in advance and not tuned.
