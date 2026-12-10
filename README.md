# RCE: Reference-Conditioned Encoder for Blood-Pressure Change Estimation from PPG

[![Paper](https://img.shields.io/badge/Paper-under%20review-lightgrey)](#-citation)
[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="assets/figures/fig1_overview.png" alt="RCE overview" width="950">
  <br>
  <em>Figure: Experimental framework. a–c, heterogeneity of the cohorts; d–f, what existing
  representations encode and the measurement and domain gaps; g, the RCE; h–i, its latent
  with direct (ABP) and proxy (PPG) input and its read-out after identity perturbation.
  Vector version: <a href="assets/figures/fig1_overview.pdf">pdf</a>.</em>
</p>

This repository contains the PyTorch implementation of the **reference-conditioned encoder
(RCE)** from *"Accurate but not transferable, from absolute states to individual changes in
physiological signal regression"*.

The RCE estimates a subject's blood-pressure **change** (ΔSBP, ΔDBP) from two
photoplethysmography (PPG) inputs of that subject: an event window and a reference (baseline)
window. It is trained with Huber regression, Rank-N-Contrast and reconstruction losses on
PulseDB and adapted to wrist PPG (Aurora-BP, laboratory and free living). The code reproduces
the final models of the paper and the analysis of what their latent representation encodes.

## 🌟 Overview

Models that regress blood pressure from PPG can rely on who the subject is rather than on how
the signal changes. The RCE addresses this in three ways:

1. **Reference conditioning.** A shared 1D ResNet encodes the event and the reference window
   of one subject; the two embeddings are concatenated and fused, `Δz = W[z_e; z_b] + c`, and
   a two-layer head predicts ΔSBP and ΔDBP.
2. **Ordering across subjects.** Each batch holds one pair per subject, and
   [Rank-N-Contrast](https://arxiv.org/abs/2210.01189) orders `Δz` by the BP change, so the
   ordering cannot rely on subject identity. A decoder reconstructs the event window from
   `[Δz; z_b]`. All losses are trained jointly: `L = L_Huber + λ(e)·L_RnC + 0.1·L_rec`,
   with `λ` ramped over the first 20 epochs.
3. **Transfer.** The PulseDB model is evaluated zero-shot and after full fine-tuning on
   wrist PPG recorded in the laboratory and in free living.

## 📈 Results

Macro skill is the mean, over four strata of the true |ΔSBP| (<20, 20–40, 40–60, >60 mmHg), of
`1 − MAE / MAE₀`, where `MAE₀` is the error of predicting no change on the same rows.
Mean ± SD over seeds 42–44; each baseline is adapted with its published fine-tuning method.

**ΔSBP macro skill (%) on unseen subjects**

| Model (input) | PulseDB, in-domain (595 subjects) | Aurora lab, wrist (127 / 163) | Aurora amb, free living (56 / 71) |
|---|---|---|---|
| Pulse-PPG (10 s) | 5.8 ± 0.0 | 21.9 ± 2.1 | 9.5 ± 3.6 |
| PaPaGei-S (10 s) | 3.2 ± 0.1 | 13.8 ± 0.4 | 9.1 ± 2.6 |
| Transformer (10 s) | 6.7 ± 0.1 | 25.5 ± 3.2 | 11.6 ± 5.9 |
| CNN-BiLSTM (3-peak) | 7.0 ± 0.4 | 28.5 ± 5.7 | **13.0 ± 4.8** |
| **RCE (10 s)** | **24.4 ± 0.3** | **36.3 ± 3.9** | 12.9 ± 10.9 |
| **RCE (3-peak)** | 23.5 ± 1.2 | 30.0 ± 2.9 | 11.6 ± 8.8 |

The RCE gains 16.5 to 21.2 points over every baseline on PulseDB and 10.8 to 22.5 points on
laboratory wrist PPG at 10 s (Holm-adjusted P = 0.0004). In free living no model differs
significantly from another.

**What the latent encodes (PulseDB, frozen latent, ridge probe on unseen subjects)**

| Measure | RCE | Baselines |
|---|---|---|
| ΔSBP probe R² | 0.20–0.21 | ≤ 0.09 |
| Probe R² after permuting the most subject-associated components (half of the latent variance) | 0.16–0.18 (78–90 % retained) | −0.05 to −0.02 |
| Identity dependence (read-out lost on unseen subjects) | 40 % | 48–70 % |

The RCE latent is still organized by subject (between-subject variance share 0.60–0.62), but
its ΔSBP read-out does not depend on the subject-associated components.

## ⚙️ Requirements

Tested with **Python 3.9** and the CUDA 12.8 build of **torch 2.8.0**; `requirements.txt` pins
the versions that produced the results.

```bash
python3.9 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e .                    # optional: `python main.py` works from the checkout
pip install -r requirements_dev.txt # black, flake8, pytest, pre-commit
MPLBACKEND=Agg pytest -q            # CPU only, synthetic data
```

LEACE erasure additionally needs `concept-erasure==0.2.4` (Python ≥ 3.10).

## 📊 Datasets & Preparation

No new data was collected. Request the datasets from their providers:

- **PulseDB v2.0** (MIMIC-III and VitalDB): [repository](https://github.com/pulselabteam/PulseDB)
- **Aurora-BP** (laboratory and ambulatory): [repository](https://github.com/microsoft/aurorabp-sample-data)

The model reads prepared stores, placed under `data/` (or any folder passed as `DATA=`):

```
data/
├── ppg_3peak_segments/<cohort>/     # 3-peak templates (500 samples), z-normalized per subject;
│                                    #   also supplies the split and each subject's reference
└── ppg_10sec_segments/<cohort>/     # 10 s windows (1250 samples), z-normalized per subject
splits/pulseDB_splitA_subjects.npz   # subject-level train / val / test assignment (3410 / 608 / 595)
```

Cohorts: `pulseDB` (source), `aurora_lab`, `aurora_amb` (targets). The 576 VitalDB subjects
used for the design ablations are all in the training or validation part of the split.

## 🚀 Running the Model

**1. Train and transfer.** `run_main_cases.sh` runs the final models as in the paper: joint
training for up to 30 epochs, continuation from the last epoch up to epoch 70 at the last
learning rate, then zero-shot evaluation and full fine-tuning on both Aurora cohorts.

```bash
bash run_main_cases.sh                              # RCE_10s and RCE_3peak, seed 42, GPU 0
SEED=43 GPU=1 CASES=RCE_10s bash run_main_cases.sh  # one case, another seed
DRY=1 bash run_main_cases.sh                        # print the commands only
```

Results are written to `results/<case>_extended/seed_<s>/` (`a_pretraining/`,
`b_transfer/<cohort>/<mode>/`, each with `best.pt`, `history.json`, `summary.json` and
`test_predictions.npz`).

**2. Evaluate.** Stratified tables, Bland–Altman plots and the day / night split:

```bash
bash eval_and_plots.sh results/RCE_10s_extended/seed_42
```

**3. Analyze the latent.** Extract the representation the regression head reads, then compute
the probe R², the identity dependence and the read-out after identity perturbation:

```bash
python -m rce.latent.extract --run_dir results/RCE_10s_extended/seed_42 --cohort pulseDB \
    --window_root data/ppg_10sec_segments --out latents/RCE_10s/pulseDB__pretrain.npz --device cuda
python -m rce.latent.analyze --latent latents/RCE_10s/pulseDB__pretrain.npz \
    --out latents/RCE_10s/pulseDB__pretrain.analysis.json
```

Every command-line flag is listed in `docs/CLI_REFERENCE.md`.

## 📁 Project Structure

```
├── main.py                     launcher for `python main.py …` (entry point rce.main:cli)
├── run_main_cases.sh           the final models of the paper
├── eval_and_plots.sh           per-run evaluation
├── splits/                     subject-level PulseDB split
├── scripts/                    extend_run.py (continue a run), row and split exports
├── src/rce/
│   ├── main.py, utils.py       command line, configuration, pretraining and transfer loops
│   ├── configs/                config_fixed.yaml, overlays.yaml, advanced.yaml
│   ├── training/               datasets, networks, losses, trainer, fine-tuning modes
│   ├── plots/                  reports and figures of a finished run
│   └── latent/                 extract.py, analyze.py, evaluations/{probes, morf_lerf, leace}
├── tests/                      pytest, CPU only
└── docs/CLI_REFERENCE.md
```

## 🧪 Reproducibility notes

- `--seed` sets the initialization and the Aurora subject split; the PulseDB split is fixed by
  `splits/pulseDB_splitA_subjects.npz`. The paper reports seeds 42, 43 and 44.
- cuDNN selects non-deterministic kernels by default, so a repeated run differs slightly from
  the original; set `torch.backends.cudnn.deterministic = True` for a bit-wise comparison.
- Every run stores its full configuration in `config_resolved.yaml` and in `best.pt["cfg"]`.
- The package also contains the objectives, backbones and fine-tuning modes of the paper's
  ablations (`--loss_modes`, `--encoder_type`, `--transfer_modes`); only the final
  configuration has a ready-made script.

## 🙏 Acknowledgements

This work was partially funded by the Open Research Data program of the ETH Board, and
Schweizer Paraplegiker Stiftung (2021-HS-348) within the Digital Transformation in
Personalized Healthcare in SCI.

## 📖 Citation

```
@article{fahmy2026rce,
  title   = {Accurate but not transferable, from absolute states to individual changes in physiological signal regression},
  author  = {Fahmy, Mariam and Ejtehadi, Mehdi and Purkayastha, Partha Sarathi and Podder, Itilekha and Smits-Serena, Ricardo and Biral, Leonardo and Paez-Granados, Diego},
  year    = {2026},
  note    = {Under review}
}
```

## 📝 License

MIT, see `LICENSE`.
