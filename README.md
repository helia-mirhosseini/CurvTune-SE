
# Audio Denoising with CT-UNet

A Curvature-Tuned Neural Network for Time–Frequency Audio Enhancement

## Overview

This repository presents a **novel audio denoising approach based on the CT (Curvature Tuning) method**, implemented within a compact U-Net–style neural architecture (**CT-UNet**).

The model operates in the **STFT time–frequency domain** and performs denoising by predicting a **magnitude mask** while preserving the original noisy phase for waveform reconstruction.

The implementation is provided as a **single Jupyter notebook (`neural_net.ipynb`)**, designed for **clarity, experimentation, and research prototyping**, rather than large-scale dataset training.

---

## Key Contributions

* Introduction of the **CT (Curvature Tuning) method** as a learnable activation modulation strategy
* A lightweight **CT-UNet** architecture for audio denoising
* Realistic synthetic noise generation (beyond simple white noise)
* End-to-end pipeline: noisy audio → denoised waveform
* **Quantitative evaluation** using SNR, RMS, correlation, and residual noise metrics

---

## The CT (Curvature Tuning) Method

### Core idea

The **CT method** introduces a **trainable curvature parameter (α)** inside neural activations.

Instead of fixed nonlinearities (ReLU, tanh, sigmoid), each CT unit can **adapt the curvature of its response during training**, smoothly transitioning between linear and nonlinear behavior based on signal characteristics.

In this implementation:

* Each CT unit contains a learnable scalar parameter α
* The activation response curvature adapts dynamically
* The network learns where sharper or gentler nonlinearities are needed

### Why CT is well-suited for audio denoising

Audio signals in the STFT domain exhibit:

* Strong local variations in time–frequency space
* Large contrast between noise-dominated and signal-dominated regions

The CT method allows the model to:

* Apply **milder transformations** in low-energy or noise-dominated regions
* Use **sharper nonlinear responses** where signal structure is strong
* Reduce over-suppression and musical noise artifacts

---

## Model Architecture (CT-UNet)

* Encoder–decoder (U-Net-like) structure
* Skip connections for fine spectral detail preservation
* **CT units replace standard activation functions**
* Output: magnitude mask constrained to the range [0, 1]

### Processing pipeline

1. Compute complex STFT of noisy audio
2. Apply magnitude compression and log scaling
3. Predict a denoising mask using CT-UNet
4. Apply the mask to the noisy magnitude
5. Reconstruct waveform using the original noisy phase
6. Perform inverse STFT

---

## Quantitative Results

All results below are obtained from the included notebook using a **single-sample proof-of-concept experiment**.

### Signal quality metrics

* **SNR before denoising (raw):** −1.58 dB

* **SNR after denoising (raw):** 7.50 dB

* **SNR improvement (raw):** +9.08 dB

* **SNR before denoising (gain-matched):** 2.31 dB

* **SNR after denoising (gain-matched):** 13.38 dB

* **SNR improvement (gain-matched):** +11.07 dB

* **Active-region SNR improvement:** +10.55 dB

### Correlation and residual noise

* Correlation (clean vs noisy): 0.642

* Correlation (clean vs denoised): **0.977**

* Residual noise power reduction (gain-matched): **92.18%**

### RMS energy comparison

* RMS clean: 0.0416
* RMS noisy (aligned): 0.0651
* RMS denoised (aligned): 0.0557

These results indicate a **substantial noise reduction with strong preservation of signal structure**, despite the extremely small training setup.

---

## Repository Structure

```
.
├── neural_net.ipynb      # Model, training, evaluation
├── README.md             # Project documentation
└── .gitignore            # Ignored files (recommended)
```

---

## Requirements

Python 3.9 or newer is recommended.

Install dependencies:

```bash
pip install numpy torch librosa soundfile matplotlib
```

Notes:

* Runs on CPU by default
* Compatible with GPU if PyTorch CUDA is available

---

## How to Run

1. Place a clean reference audio file in the project directory:

```
clean_audio.m4a
```

2. Open and run the notebook:

```bash
jupyter notebook neural_net.ipynb
```

3. The notebook will:

* Generate realistic noisy audio
* Train the CT-UNet
* Output a denoised waveform

4. Output file:

```
denoised_audio.wav
```

---

## Limitations

* Training is performed on **a single or very small number of samples**
* Results are **illustrative, not benchmark-level**
* Phase is reused from the noisy signal (no phase enhancement)

For production-level systems, the following would be required:

* Larger datasets
* Longer training schedules
* Perceptual loss functions
* Phase-aware or complex-valued modeling

---

## Future Work

* Formal mathematical analysis of CT curvature behavior
* Dataset-level evaluation (speech, music, environmental noise)
* Extension to complex-valued masking
* Systematic comparison with ReLU, GELU, Swish, and other activations

