
<div align="center">

# CurvTune-SE

### Curvature-Tuned Phase-Aware Speech Enhancement

**Low-Complexity Phase-Aware Speech Enhancement with  
Curvature-Tuned Nonlinear Adaptation for Edge Devices**

![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-VoiceBank%2BDEMAND-467599?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-Complex_U--Net-35454C?style=flat-square)
![Parameters](https://img.shields.io/badge/Parameters-253.37K-5C8491?style=flat-square)
![Research](https://img.shields.io/badge/Research-Speech_Enhancement-AC8E69?style=flat-square)

**Helia Sadat Mirhosseini · Vahid Bahrami · Zhila Amini-Sheshdeh**

Department of Engineering, Alzahra University, Tehran, Iran

[Overview](#overview) ·
[Architecture](#architecture) ·
[Results](#experimental-results) ·
[Dataset](#dataset) ·
[Citation](#citation)

</div>

---

## Overview

CurvTune-SE investigates a lightweight, phase-aware speech
enhancement framework based on a five-level complex U-Net
with channel-wise Curvature Tuning (CT).

The research explores how learnable nonlinear adaptation
can improve speech enhancement performance while introducing
minimal additional model parameters.

The framework operates in the complex time-frequency domain,
preserving phase information throughout the enhancement process.

### Key contributions

- Compact five-level complex U-Net architecture.
- Channel-wise curvature-tuned nonlinear adaptation.
- Phase-aware enhancement through complex ratio masking.
- Power-law spectral compression.
- Comparative evaluation against complex ReLU baselines.
- Analysis of model complexity and parameter efficiency.
- Ablation studies and utterance-level evaluation.

---

## Architecture

The proposed framework processes noisy speech through
the following stages:

```mermaid
flowchart TD
    A["Noisy Speech"] --> B["Complex STFT"]
    B --> C["Power-Law Compression"]
    C --> D["Complex Encoder"]
    D --> E["Curvature-Tuned Bottleneck"]
    E --> F["Complex Decoder"]
    D -. Skip Connections .-> F
    F --> G["Complex Ratio Mask"]
    G --> H["Inverse Compression and iSTFT"]
    H --> I["Enhanced Speech"]

    classDef signal fill:#35454C,color:#FFFFFF,stroke:#35454C
    classDef processing fill:#E8EFF2,color:#35454C,stroke:#5C8491
    classDef novelty fill:#AC8E69,color:#FFFFFF,stroke:#AC8E69

    class A,I signal
    class B,C,D,F,G,H processing
    class E novelty
```

The complete architecture diagram is available here:

[View architecture diagram (PDF)](speech_enhancement_architecture.pdf)

---

## Experimental Results

### Improved Curvature-Tuned Configuration

<div align="center">

| PESQ | STOI | SI-SDR |
|:---:|:---:|:---:|
| **2.4808** | **0.9314** | **18.8455 dB** |

</div>

### Model Complexity

| Metric | Value |
|---|---:|
| Trainable parameter elements | 253,370 |
| Additional parameter elements | 1,080 |
| Parameter overhead | 0.428% |
| Estimated FP16 parameter storage | 0.4833 MiB |

The FP16 storage estimate represents model parameters only.
It does not include runtime activations, intermediate tensors,
or framework overhead.

### Overall Performance

<div align="center">

<img src="Publication_Figures/Fig_Overall_Performance.png"
     alt="Overall speech enhancement performance"
     width="90%">

</div>

### Curvature Tuning vs. ReLU

<div align="center">

<img src="Publication_Figures/Fig_Matched_CT_vs_ReLU.png"
     alt="Matched CT and ReLU comparison"
     width="90%">

</div>

### Optimization Progression

<div align="center">

<img src="Publication_Figures/Fig_CT_Optimization_Progression.png"
     alt="Curvature tuning optimization progression"
     width="90%">

</div>

The improved CT configuration and the matched CT/ReLU
comparison should be interpreted separately because
their optimization protocols differ.

---

## Repository Structure

```text
CurvTune-SE/
│
├── experiments/
│   ├── absolute_waveform_relu_baseline/
│   ├── five_level_complex_ct/
│   ├── five_level_complex_ct_improved/
│   ├── five_level_complex_ct_joint/
│   ├── five_level_complex_ct_revised_all_layers/
│   ├── five_level_complex_ct_stronger_bd_warmup/
│   ├── five_level_complex_relu_joint/
│   ├── activation_comparison.csv
│   └── ct_vs_relu_statistical_tests.csv
│
├── Paper_Figures/
├── Publication_Figures/
├── edge_device_ablation_results.csv
├── speech_enhancement_architecture.pdf
├── .gitignore
└── README.md
```

---

## Experimental Configurations

| Experiment | Description |
|---|---|
| `absolute_waveform_relu_baseline` | Absolute waveform ReLU baseline |
| `five_level_complex_ct` | Original curvature-tuned configuration |
| `five_level_complex_ct_improved` | Improved CT configuration |
| `five_level_complex_ct_joint` | Joint CT configuration |
| `five_level_complex_ct_revised_all_layers` | All-layer CT configuration |
| `five_level_complex_ct_stronger_bd_warmup` | CT bottleneck warmup configuration |
| `five_level_complex_relu_joint` | Complex ReLU reference configuration |

Depending on the experimental configuration, the
directories contain:

- Trained model checkpoints (`.pt`)
- Experimental configurations (`config.json`)
- Training history
- Utterance-level evaluation results
- Aggregate performance metrics
- Learned curvature parameters
- Enhanced test audio
- Metric failure records

---

## Dataset

The experiments were conducted using the publicly
available **VoiceBank+DEMAND** speech enhancement dataset.

The dataset contains clean and noisy speech recordings
for supervised speech enhancement research.

The original dataset is not redistributed in this repository.

**Dataset source:**

[VoiceBank+DEMAND — University of Edinburgh DataShare](https://doi.org/10.7488/ds/2117)

---

## Evaluation Metrics

| Metric | Description | Objective |
|---|---|:---:|
| PESQ | Perceptual Evaluation of Speech Quality | Higher ↑ |
| STOI | Short-Time Objective Intelligibility | Higher ↑ |
| SI-SDR | Scale-Invariant Signal-to-Distortion Ratio | Higher ↑ |

The repository includes aggregate and utterance-level
evaluation results, comparative analyses, and statistical
tests for the reported experiments.

---

## Research Artifacts

Clone the repository:

```bash
git clone https://github.com/helia-mirhosseini/CurvTune-SE.git
cd CurvTune-SE
```

The experimental artifacts can be accessed through
the `experiments/` directory.

For example, the improved CT configuration is available at:

```text
experiments/five_level_complex_ct_improved/
```

The corresponding model checkpoint, configuration,
training history and evaluation results are provided
in this directory.

The repository currently provides experimental artifacts.
Complete training and inference instructions require
the corresponding implementation files.

---

## Figures and Supplementary Results

| Resource | Location |
|---|---|
| Publication-ready figures | [Publication_Figures](Publication_Figures/) |
| Additional scientific figures | [Paper_Figures](Paper_Figures/) |
| Master experimental results | [CSV](Paper_Figures/master_experiment_results.csv) |
| Activation comparison | [CSV](experiments/activation_comparison.csv) |
| Statistical tests | [CSV](experiments/ct_vs_relu_statistical_tests.csv) |
| Complexity ablation results | [CSV](edge_device_ablation_results.csv) |
| Architecture diagram | [PDF](speech_enhancement_architecture.pdf) |

---

## Data Availability

Experimental configurations, trained model checkpoints,
evaluation results and supplementary figures associated
with this research are available in this repository.

The original VoiceBank+DEMAND dataset is available
through its public data repository and is not duplicated here.

---

## Citation

If you use the research artifacts provided in this
repository, please cite the associated manuscript.

```bibtex
@unpublished{mirhosseini_curvtune_se,
  title  = {Low-Complexity Phase-Aware Speech Enhancement
            with Curvature-Tuned Nonlinear Adaptation
            for Edge Devices},
  author = {Mirhosseini, Helia Sadat and
            Bahrami, Vahid and
            Amini-Sheshdeh, Zhila},
  note   = {Research manuscript},
  url    = {https://github.com/helia-mirhosseini/CurvTune-SE}
}
```

Publication details will be updated when available.

---

## Authors

- **Helia Sadat Mirhosseini**
- **Vahid Bahrami**
- **Zhila Amini-Sheshdeh**

Department of Engineering  
Alzahra University, Tehran, Iran

---

## License

A repository license has not yet been specified.
Please contact the authors regarding reuse permissions.

---

<div align="center">

**CurvTune-SE**

*Phase-Aware Speech Enhancement · Nonlinear Adaptation ·
Parameter Efficiency*

</div>
