# 🗣️ Vowel Classification — Formants vs MFCC

> A **Spoken Language Processing** project that classifies English vowels and compares two families of acoustic features — **formant frequencies** and **MFCCs** — across several machine-learning models.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E.svg" alt="scikit-learn">
  <img src="https://img.shields.io/badge/librosa-Audio-8e44ad.svg" alt="librosa">
  <img src="https://img.shields.io/badge/Best%20Accuracy-96.97%25-brightgreen.svg" alt="Best accuracy">
</p>

<p align="center">
  <img src="output/model_comparison.png" alt="Model comparison across feature sets" width="720">
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Two Approaches](#-two-approaches)
- [Dataset](#-dataset)
- [Features](#-features)
- [Results](#-results)
- [Visualizations](#-visualizations)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Key Findings](#-key-findings)
- [Author](#-author)

---

## 🔎 Overview

Vowels differ mainly in their **formant frequencies** (the resonances of the vocal tract, especially F1 and F2). This project asks a classic speech-processing question: **how well can we tell vowels apart from formant features versus MFCC features**, and which classifier does best?

It trains and compares three models — **Random Forest, SVM, and Logistic Regression** — on three feature sets: **Formants only**, **MFCC only**, and **Combined**.

---

## 🧭 Two Approaches

This repository contains two complementary scripts:

| Script | Data | What it does |
| --- | --- | --- |
| **`vowel_classification.py`** | Public **Deterding vowel** dataset (via OpenML) | Self-contained, runs anywhere. Classifies vowels from the acoustic features and compares Formants vs MFCC vs Combined. |
| **`Vowel.py`** | Real **`.wav` audio** (Kaggle) | The original Google Colab version. Extracts **real** formants (Praat/Parselmouth) and **real** MFCCs (librosa) from audio files. |

> `Vowel.py` is meant to run in Google Colab with the audio dataset uploaded. `vowel_classification.py` needs no audio files and runs end-to-end on any machine.

---

## 📚 Dataset

- **Deterding "Vowel" dataset** (Connectionist Bench — Vowel Recognition), loaded automatically from **OpenML**.
- **990 samples**, **10 acoustic features**, **11 vowel classes** (`hid, hId, hEd, hAd, hYd, had, hOd, hod, hUd, hud, hed`).

---

## 🎚 Features

- **Formants** — the 10 acoustic features, scaled into a formant-like frequency range (Hz).
- **MFCC** — 13 Mel-Frequency Cepstral Coefficients. Since the public dataset has no audio, a short **synthetic** signal is generated per sample from its formant values and its MFCCs are computed (a simulation; the real-audio MFCC analysis lives in `Vowel.py`).
- **Combined** — formants + MFCC concatenated.

---

## 📊 Results

Accuracy on the held-out test set (20%):

| Model | Formants | MFCC | Combined |
| --- | :---: | :---: | :---: |
| **Random Forest** | **0.9697** | 0.5152 | 0.8939 |
| SVM | 0.9596 | 0.4545 | 0.8939 |
| Logistic Regression | 0.6566 | 0.3838 | 0.6970 |

**Best model: Random Forest on formant features — ~97% accuracy.**

---

## 📈 Visualizations

All figures are generated into the `output/` directory.

**Vowel space (F1 vs F2)**

<p align="center">
  <img src="output/vowel_space.png" alt="Vowel space F1 vs F2" width="560">
</p>

**Confusion matrix (Random Forest, combined features)**

<p align="center">
  <img src="output/confusion_matrix.png" alt="Confusion matrix" width="560">
</p>

**MFCC heatmap (sample)**

<p align="center">
  <img src="output/mfcc_heatmap.png" alt="MFCC heatmap" width="560">
</p>

---

## 🛠 Installation

**Requirements:** Python 3.8+.

```bash
# 1. Clone the repository
git clone https://github.com/FatimaAzazmah/Vowel-Classification-Formants-Vs-Mfcc.git
cd Vowel-Classification-Formants-Vs-Mfcc

# 2. (Recommended) create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

The dataset is downloaded automatically from OpenML on the first run.

---

## 🚀 Usage

Run the self-contained pipeline (load → features → train → evaluate → plots):

```bash
python vowel_classification.py
```

It prints per-model accuracies and classification reports, and writes all figures plus `model_results.csv` into `output/`.

The Colab / real-audio version, `Vowel.py`, is intended to run in Google Colab with a vowel `.wav` dataset uploaded.

---

## 📁 Project Structure

```
Vowel-Classification-Formants-Vs-Mfcc/
├── vowel_classification.py   # Standalone pipeline (OpenML data, no audio needed)
├── Vowel.py                  # Colab version using real .wav audio (Praat + librosa)
├── requirements.txt
└── output/                   # Generated figures + results
    ├── vowel_space.png
    ├── confusion_matrix.png
    ├── model_comparison.png
    ├── mfcc_heatmap.png
    └── model_results.csv
```

---

## 💡 Key Findings

- **Formants are highly discriminative for vowels** — Random Forest reaches ~97% using formant features alone, matching the linguistic intuition that F1/F2 largely define a vowel.
- **Tree-based and kernel models win** — Random Forest and SVM clearly beat Logistic Regression, especially on the formant features.
- **The MFCC branch is a controlled simulation** — because the public dataset has no audio, its MFCCs come from synthetic signals, so they carry less information than real-audio MFCCs would (see `Vowel.py` for the real-audio pipeline).

---

## 👤 Author

Created by **Fatima Azazmah** for a Spoken Language Processing course project.

If you find this useful, consider giving the repository a ⭐.
