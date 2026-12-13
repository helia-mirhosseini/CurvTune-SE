<div align="center">

# CT-UNet · Curvature-Tuned Speech Enhancement

**Adaptive nonlinearities. Phase-aware reconstruction. Compact neural networks.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![DSP](https://img.shields.io/badge/Signal_Processing-STFT-526D82?style=flat-square)
![Dataset](https://img.shields.io/badge/VoiceBank%2BDEMAND-287D79?style=flat-square)
![Research](https://img.shields.io/badge/Research-Manuscript-526D82?style=flat-square)

[Architecture](#architecture) · [Results](#research-results) · [Run the prototype](#run-the-public-prototype) · [Manuscript](#research-manuscript)

| **252,418** | **+0.051%** | **2.4808** | **18.85 dB** |
| :---: | :---: | :---: | :---: |
| CT parameters (total) | Parameter overhead | PESQ | SI-SDR |

*Manuscript results · VoiceBank+DEMAND · 824 test utterances*

</div>

---

## Overview

CT-UNet investigates whether channel-wise **Curvature Tuning (CT)** can improve the expressive flexibility of a compact speech-enhancement network without substantially increasing its parameter count. The research framework uses a five-level U-Net, power-law compressed complex spectrograms and complex ratio masking to reconstruct both magnitude and phase.

> [!NOTE]
> **Implementation status:** the public notebook is an earlier magnitude-masking proof of concept that retains noisy phase. The architecture and benchmark results in the research sections below describe the manuscript's later complex-domain experiments, not results reproduced by the current public notebook. The full benchmark implementation and checkpoints are not yet documented as available here.

## Architecture

```mermaid
flowchart TD
    A[Noisy waveform] --> B[STFT]
    B --> C[Power-law compression: alpha = 0.3]
    C --> D[Real and imaginary channels]
    D --> E[Five-level encoder]
    E --> F[Channel-wise CT bottleneck]
    F --> G[Symmetric decoder]
    E -. RI-preserving skip connections .-> G
    G --> H[Complex ratio mask]
    C --> I[Complex multiplication]
    H --> I
    I --> J[Inverse power-law expansion]
    J --> K[Inverse STFT]
    K --> L[Enhanced waveform]
    classDef signal fill:#dce7f1,stroke:#52789a,color:#182c40;
    classDef adaptive fill:#dceee8,stroke:#378477,color:#183d37;
    class B,C,D,E,G,J,K signal;
    class F,H,I,L adaptive;
```

### 01 · Complex-domain signal representation

The noisy waveform is transformed into an STFT representation. Power-law compression reduces spectral dynamic range while retaining phase. Real and imaginary components are stacked as two input channels, allowing standard real-valued 2D convolutions.

### 02 · Curvature Tuning

The CT unit blends a reparameterized sigmoid-weighted linear activation with a scaled Softplus. Each bottleneck channel has learnable curvature and mixing parameters, beta and c. The bottleneck placement limits additional parameter cost.

$$\phi_{\beta,c}(x)=c\,x\,\sigma(\eta x)+(1-c)\frac{\log(1+e^{\gamma x})}{\gamma}$$

The stabilized scaling factors are $\eta=\beta/(1-\beta+\epsilon)$ and $\gamma=1/(1-\beta+\epsilon)$, with $\epsilon=10^{-6}$.

```mermaid
flowchart LR
    X[Bottleneck features] --> S[Scaled SiLU path]
    X --> P[Scaled Softplus path]
    S --> M[Learnable weighted sum]
    P --> M
    M --> Y[Adaptive activation]
    classDef ct fill:#dceee8,stroke:#378477,color:#183d37;
    class S,P,M ct;
```

The matched CT model introduces only 128 parameters relative to the complex ReLU reference (252,290 parameters). The final improved experiment also adjusts backbone and curvature learning rates; it is not a frozen-backbone-only comparison.

### 03 · Phase-aware masking and optimization

The decoder estimates a complex mask whose real and imaginary components jointly modify the compressed spectrum through complex multiplication. Inverse compression and iSTFT reconstruct the waveform.

The improved system uses a joint objective combining complex spectral L1, waveform L1 and a log-magnitude reconstruction term:

$$\mathcal L=\mathcal L_{complex}+\mathcal L_{time}+0.1\mathcal L_{logmag}$$

## Research results

### VoiceBank+DEMAND benchmark

| Configuration | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ |
| --- | ---: | ---: | ---: |
| Noisy input | 1.9707 | 0.9210 | 8.4455 |
| Waveform ReLU | 2.2858 | 0.9240 | 17.6880 |
| Initial complex CT | 2.4009 | 0.9280 | 18.7510 |
| Initial joint CT | 2.4560 | 0.9309 | 18.8079 |
| Complex ReLU | 2.4766 | 0.9314 | 18.8332 |
| **Improved CT** | **2.4808** | **0.9314** | **18.8455** |
| Stronger CT + warm-up | 2.4703 | 0.9308 | 18.6754 |

```text
SI-SDR improvement over noisy input (dB)
Waveform ReLU     ██████████████████    +9.2425
Complex ReLU      █████████████████████ +10.3877
Improved CT       █████████████████████ +10.4000
```

### What the experiments reveal

- **Phase-aware processing matters:** the largest overall gains are associated with the transition to complex-domain enhancement, not CT alone.
- **Curvature requires careful optimization:** the initial matched CT variant slightly underperforms the complex ReLU control.
- **More adaptation is not always better:** extending CT to the bottleneck and decoder with warm-up does not improve the strongest configuration.
- **Compact architecture:** CT introduces approximately 0.051% parameter overhead. Recorded GPU notebook evaluations show real-time factors below one; embedded-device performance has not yet been established.

> [!IMPORTANT]
> The improved CT model's advantage over complex ReLU is small, and the final optimization recipes differ. Statistical significance has not been established for the improved CT comparison. The available paired Wilcoxon analysis concerns the stronger CT variant, not the best-performing improved CT model. No quantitative claim is made for the unfinished all-layer CT experiment.

## Experimental configuration

| Setting | Manuscript configuration |
| --- | --- |
| Dataset | VoiceBank+DEMAND |
| Training partition | 11,572 paired utterances before validation separation |
| Validation speakers | p226, p287 |
| Official test partition | 824 paired utterances |
| Sampling rate | 16 kHz |
| Training segment | 32,000 samples (2 seconds) |
| STFT | FFT 512, Hann window 512, hop 128 |
| Power-law exponent | 0.3 |
| Optimizer | AdamW, weight decay 1e-4 |
| Improved CT learning rates | Backbone 3e-4; CT 1e-3 |
| Training | Up to 50 epochs, batch size 8, gradient clipping 5 |
| Scheduling | Validation patience 3, factor 0.5; early stopping patience 8 |
| Seed | 42 for controlled configurations |

## Run the public prototype

The available notebook demonstrates the earlier magnitude-mask CT-UNet workflow, including synthetic noise, training, waveform reconstruction and signal-quality evaluation.

```bash
git clone https://github.com/helia-mirhosseini/audio_denoising.git
cd audio_denoising
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch librosa soundfile matplotlib notebook
jupyter notebook neural_net.ipynb
```

Provide a clean reference audio file named `clean_audio.m4a` as described in the original prototype instructions. The documented output is `denoised_audio.wav`. These instructions reflect the existing README and have not been independently execution-tested.

### Prototype results (single sample)

| Metric | Noisy | Denoised |
| --- | ---: | ---: |
| Raw SNR (dB) | -1.58 | 7.50 |
| Gain-matched SNR (dB) | 2.31 | 13.38 |
| Correlation with clean signal | 0.642 | 0.977 |

Gain-matched residual noise power reduction: **92.18%**. These prototype measurements are not directly comparable with the manuscript benchmark results.

## Engineering roadmap

- [ ] Release the complex-domain implementation and configuration files, subject to manuscript and co-author permissions.
- [ ] Add dependency lockfile, checkpoints and reproducible evaluation instructions.
- [ ] Add waveform and spectrogram demonstrations using redistributable audio.
- [ ] Retrain matched ReLU and CT variants under identical optimization across multiple seeds.
- [ ] Add unit tests for complex multiplication, compression and waveform reconstruction.
- [ ] Benchmark CPU and embedded inference with synchronized timing.

## Research manuscript

**Low-Complexity Phase-Aware Speech Enhancement with Curvature-Tuned Nonlinear Adaptation for Edge Devices**  
Helia Sadat Mirhosseini and Vahid Bahrami.  
Research manuscript; not presented here as a published article.

```bibtex
@unpublished{mirhosseini_bahrami_ctunet,
  title  = {Low-Complexity Phase-Aware Speech Enhancement with Curvature-Tuned Nonlinear Adaptation for Edge Devices},
  author = {Mirhosseini, Helia Sadat and Bahrami, Vahid},
  note   = {Research manuscript}
}
```

---

<div align="center">

Efficient AI · Neural signal processing · [Helia Mirhosseini](https://github.com/helia-mirhosseini)

</div>
