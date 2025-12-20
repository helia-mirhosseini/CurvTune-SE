
# Audio Denoising with CT-UNet

*A Curvature-Tuned Neural Network for Time–Frequency Audio Enhancement*

## Overview

This repository presents a **novel audio denoising approach based on the CT (Curvature Tuning) method**, implemented within a compact U-Net–style neural architecture (CT-UNet).
The model operates in the **STFT time–frequency domain** and learns to suppress noise by predicting a magnitude mask while preserving phase information.

The implementation is provided as a single Jupyter notebook (`neural_net.ipynb`) and is designed for clarity, experimentation, and research prototyping rather than large-scale dataset training.

---

## Key Contributions

* Introduction of the **CT (Curvature Tuning) method** as a new neural modulation strategy
* A lightweight **CT-UNet** architecture for audio denoising
* Realistic synthetic noise generation (beyond white noise)
* End-to-end pipeline: noisy audio → denoised waveform
* Quantitative evaluation using SNR and RMS metrics

---

## The CT (Curvature Tuning) Method – New Approach

The **CT method** is a newly proposed approach that introduces **learnable curvature control inside neural activations**.

### Core idea

Instead of using fixed nonlinearities (ReLU, tanh, sigmoid), the CT method embeds a **trainable curvature parameter** that allows the network to dynamically adjust the shape of its activation response during training.

In this implementation:

* Each CT unit contains a learnable scalar parameter (α)
* The activation smoothly transitions between linear and nonlinear behavior
* The network adapts its response curvature based on signal complexity

### Why this matters for audio denoising

Audio signals exhibit:

* Strong local dynamics in time–frequency space
* Large variance between noise-dominant and signal-dominant regions

The CT method allows the model to:

* Apply **gentler transformations** in low-energy regions
* Use **sharper nonlinear responses** where signal structure is strong
* Reduce over-suppression and musical noise artifacts

This makes CT particularly well-suited for **STFT-based audio enhancement**, where fixed activations often underperform.

---

## Model Architecture (CT-UNet)

* Encoder–decoder (U-Net-like) structure
* Skip connections for fine spectral detail preservation
* CT units used in place of standard activations
* Output: magnitude mask in the range [0, 1]

### Processing pipeline

1. Compute complex STFT of noisy audio
2. Apply magnitude compression and log scaling
3. Predict a denoising mask using CT-UNet
4. Apply mask to noisy magnitude
5. Reconstruct waveform using noisy phase (complex unit)
6. Inverse STFT

---

## Repository Structure

```
.
├── neural_net.ipynb      # Main notebook (model, training, evaluation)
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
* Compatible with GPU if PyTorch CUDA is installed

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

3. The notebook can:

   * Generate a realistic noisy signal
   * Train the CT-UNet
   * Output a denoised waveform

4. Output file:

   ```
   denoised_audio.wav
   ```

---

## Evaluation Metrics

The notebook reports:

* Signal-to-Noise Ratio (SNR) before and after denoising
* RMS energy comparison
* Spectrogram visualizations (clean vs noisy vs denoised)

---

## Limitations and Notes

* Training is performed on a **single or very small number of samples**
* Intended for **method demonstration and research exploration**
* For production use:

  * Larger datasets
  * Longer training
  * Perceptual loss functions
  * Phase-aware modeling would be required

---

## Future Work

* Formal mathematical analysis of CT curvature behavior
* Dataset-level evaluation (speech, music, environmental noise)
* Extension to complex-valued masking
* Comparison with standard activations (ReLU, GELU, Swish)
