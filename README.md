# RCE: Reference-Conditioned Encoder for Blood-Pressure Change Estimation from PPG

**Accurate but not transferable, from absolute states to individual changes in physiological signal regression**

[![Paper](https://img.shields.io/badge/Paper-under%20review-lightgrey)](#-citation)
[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg)](https://pytorch.org/)

This repository contains the official PyTorch implementation of the **reference-conditioned
encoder (RCE)**.

RCE estimates changes in blood pressure (ΔSBP, ΔDBP) from photoplethysmography (PPG). It
compares an event window with a reference window of the same subject, is pretrained on
PulseDB, and transfers to wrist PPG recorded in the laboratory and in free living (Aurora-BP).

## 🌟 Overview

PPG models can predict blood pressure from who the subject is rather than from how the signal
changes. RCE is designed to learn the change instead:

1. **Reference conditioning.** A shared 1D ResNet encodes the event and the reference window.
   The two embeddings are fused, and a regression head predicts ΔSBP and ΔDBP.
2. **Ordering across subjects.** Each batch holds one pair per subject.
   [Rank-N-Contrast](https://arxiv.org/abs/2210.01189) orders the fused embeddings by BP
   change, and a decoder reconstructs the event window. Regression, ranking and reconstruction
   are trained jointly.
3. **Transfer.** The pretrained model is evaluated zero-shot and after full fine-tuning on
   wrist PPG.

<p align="center">
  <img src="assets/figures/fig1_overview.png" alt="RCE overview" width="950">
  <br>
  <em>Figure: Experimental framework. (a–c) Heterogeneity of the cohorts. (d–f) What existing
  representations encode, and the measurement and domain gaps. (g) RCE. (h–i) The RCE latent
  and its read-out after identity perturbation.</em>
</p>

## 📈 Results

Macro skill is the error reduction over predicting no change, `1 − MAE / MAE₀`, averaged over
four |ΔSBP| strata (<20, 20–40, 40–60, >60 mmHg). Values are mean ± SD over three seeds.

**ΔSBP macro skill (%) on unseen subjects**

| Model (input) | PulseDB | Aurora lab (wrist) | Aurora amb (free living) |
|---|---|---|---|
| Pulse-PPG (10 s) | 5.8 ± 0.0 | 21.9 ± 2.1 | 9.5 ± 3.6 |
| PaPaGei-S (10 s) | 3.2 ± 0.1 | 13.8 ± 0.4 | 9.1 ± 2.6 |
| Transformer (10 s) | 6.7 ± 0.1 | 25.5 ± 3.2 | 11.6 ± 5.9 |
| CNN-BiLSTM (3-peak) | 7.0 ± 0.4 | 28.5 ± 5.7 | **13.0 ± 4.8** |
| **RCE (10 s)** | **24.4 ± 0.3** | **36.3 ± 3.9** | 12.9 ± 10.9 |
| **RCE (3-peak)** | 23.5 ± 1.2 | 30.0 ± 2.9 | 11.6 ± 8.8 |

**Latent read-out (PulseDB, ridge probe on unseen subjects)**

| Measure | RCE | Baselines |
|---|---|---|
| ΔSBP probe R² | 0.20–0.21 | ≤ 0.09 |
| Probe R² after permuting the subject-associated components | 0.16–0.18 | −0.05 to −0.02 |
| Identity dependence | 40 % | 48–70 % |

## ⚙️ Requirements

The code is tested with **Python 3.9** and **PyTorch 2.8** (CUDA 12.8).

```bash
python3.9 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e .                      # optional
```

LEACE erasure also requires `concept-erasure==0.2.4` (Python ≥ 3.10).

## 📊 Datasets & Preparation

Request the datasets from their providers:

- **PulseDB v2.0** (MIMIC-III and VitalDB): [repository](https://github.com/pulselabteam/PulseDB)
- **Aurora-BP**: [repository](https://github.com/microsoft/aurorabp-sample-data)

Place the prepared stores under `data/`, or pass another folder with `DATA=`:

```
├── data/
│   ├── ppg_3peak_segments/<cohort>/   # 3-peak templates (500 samples)
│   └── ppg_10sec_segments/<cohort>/   # 10 s windows (1250 samples)
└── splits/
    └── pulseDB_splitA_subjects.npz    # subject-level train / val / test split
```

Cohorts are `pulseDB` (source), `aurora_lab` and `aurora_amb` (targets). Signals are
z-normalized per subject.

## 🚀 Running the Model

### 1. Training and transfer

Train the final models and fine-tune them on both Aurora cohorts:

```bash
bash run_main_cases.sh                               # RCE_10s and RCE_3peak, seed 42, GPU 0
SEED=43 GPU=1 CASES=RCE_10s bash run_main_cases.sh   # one case, another seed
DRY=1 bash run_main_cases.sh                         # print the commands only
```

Results are saved to `results/<case>_extended/seed_<seed>/`.

### 2. Evaluation

Create the stratified tables and Bland–Altman plots of a run:

```bash
bash eval_and_plots.sh results/RCE_10s_extended/seed_42
```

### 3. Latent analysis

Extract the latent representation, then compute the probe R², the identity dependence and the
read-out after identity perturbation:

```bash
python -m rce.latent.extract --run_dir results/RCE_10s_extended/seed_42 --cohort pulseDB \
    --window_root data/ppg_10sec_segments --out latents/RCE_10s/pulseDB__pretrain.npz --device cuda
python -m rce.latent.analyze --latent latents/RCE_10s/pulseDB__pretrain.npz \
    --out latents/RCE_10s/pulseDB__pretrain.analysis.json
```

See `docs/CLI_REFERENCE.md` for all command-line options.

## 📁 Project Structure

```
├── run_main_cases.sh     # final models of the paper
├── eval_and_plots.sh     # evaluation of a run
├── main.py               # training entry point
├── scripts/              # run continuation and split exports
├── splits/               # subject-level PulseDB split
├── src/rce/
│   ├── configs/          # model and training configuration
│   ├── training/         # datasets, networks, losses, trainer
│   ├── plots/            # reports and figures
│   └── latent/           # latent extraction and analysis
├── tests/
└── docs/
```

## 🧪 Reproducibility notes

- The paper reports seeds 42, 43 and 44. The PulseDB split is fixed; `--seed` sets the
  initialization and the Aurora subject split.
- Each model is trained for up to 30 epochs and then continued to 70 epochs, as in the paper.
- Small numerical differences may occur across hardware and CUDA versions.
- Every run saves its full configuration in `config_resolved.yaml`.

## 🙏 Acknowledgements

This work was partially funded by the Open Research Data program of the ETH Board, and
Schweizer Paraplegiker Stiftung (2021-HS-348) within the Digital Transformation in
Personalized Healthcare in SCI.

## 📖 Citation

If you find this code useful for your research, please consider citing:

```
@article{fahmy2026rce,
  title   = {Accurate but not transferable, from absolute states to individual changes in physiological signal regression},
  author  = {Fahmy, Mariam and Ejtehadi, Mehdi and Purkayastha, Partha Sarathi and Podder, Itilekha and Smits-Serena, Ricardo and Biral, Leonardo and Paez-Granados, Diego},
  year    = {2026},
  note    = {Under review}
}
```

## © Copyright

Copyright (c) 2026 SCAI Lab, ETH Zurich. All rights reserved.
