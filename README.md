# ✍️ Graphology AI — CNN-Based Handwriting Personality Analysis

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange?style=for-the-badge&logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=for-the-badge&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**A deep learning system that analyses handwriting images and predicts personality traits using a Dual-Stream CNN combined with classical computer vision feature extraction.**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [Architecture](#-architecture) • [Novel Contribution](#-novel-contribution-temporal-personality-drift-tpd)

</div>

---

## 📌 Project Overview

Graphology AI is a college project that implements a complete machine learning pipeline for handwriting personality analysis. The system:

- Takes a **photograph or scan** of any handwriting sample as input
- Runs it through a **5-stage preprocessing pipeline**
- Extracts **9 handwriting features** using computer vision
- Feeds them through a trained **Dual-Stream CNN**
- Produces a **detailed personality report** covering 7 psychological traits
- Deploys everything as a **web application** you can run locally

This project introduces a **novel contribution** to computational graphology: **Temporal Personality Drift (TPD)** — the first system to track how handwriting features evolve across a writing session.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 Dual-Stream CNN | Combines raw image features (CNN) with 9 hand-crafted graphological measurements |
| 📊 7 Personality Traits | Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism, Optimism, Self-Esteem |
| 🔬 9 Feature Extractors | Baseline, Slant, T-bar, F-bar, Z-bar, Letter Size, Spacing, Margins, Ink Density |
| ⏱️ TPD Analysis (Novel) | Tracks feature drift across 5 temporal windows — no other graphology system does this |
| 📝 Auto Conclusions | 69 pre-written conclusions for every possible feature measurement outcome |
| 🌐 Web Application | Full Streamlit app with dark UI, trait bars, radar chart, and personality report |
| 🔄 Fallback Mode | Rule-based prediction if no trained model is present — app always works |

---

## 🖥️ Demo

When you run the web app and upload a handwriting image, you get:

```
✍ Annotated Image      → letter bounding boxes + baseline line
📊 Personality Traits  → 7 trait bars (0.0 – 1.0) + radar chart
🔬 Feature Analysis    → 10 sections, each with value + score + conclusion
⏱ TPD Chart           → 5-window drift plot for each key feature
📄 Personality Report  → full paragraph conclusion auto-generated
```

---

## 📁 Repository Structure

```
graphology-ai/
│
├── app.py                        # Streamlit web application (1411 lines)
├── graphology_cnn.py             # CNN model + training pipeline (985 lines)
├── conclusions.py                # Auto conclusions dictionary (740 lines)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── best_graphology_model.keras   # ← NOT included (generate by training)
│
└── samples/                      # (optional) test handwriting images
    └── sample1.png
```

> ⚠️ The trained model file (`best_graphology_model.keras`) is not included in this repo because of file size. Generate it by running `python graphology_cnn.py` after downloading the IAM dataset.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/graphology-ai.git
cd graphology-ai
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the IAM Handwriting Dataset

The model trains on the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) (words subset).

1. Register at https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
2. Download `words.tgz`
3. Extract to your machine — you will get a folder like `iam_words/words/`

### 4. Set your dataset path

Open `graphology_cnn.py` and update line ~55:

```python
BASE_PATH = "/path/to/your/iam_words/words/"
```

For example:
```python
# Mac / Linux
BASE_PATH = "/Users/yourname/Downloads/iam_words/words/"

# Windows
BASE_PATH = "C:/Users/yourname/Downloads/iam_words/words/"
```

---

## 🚀 Usage

### Step 1 — Train the model

```bash
python graphology_cnn.py
```

This will:
- Load up to 5,000 images from the IAM dataset
- Filter writers with fewer than 8 images (for training stability)
- Train for up to 100 epochs (EarlyStopping will stop at the best point)
- Save `best_graphology_model.keras` in the same folder
- Save `training_accuracy.png` (training curves)

Training takes **30–60 minutes** on a CPU, or **5–10 minutes** with a GPU.

### Step 2 — Launch the web app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

### Step 3 — Analyse handwriting

1. Upload any handwriting image (PNG or JPG)
2. Click **Analyse Handwriting**
3. View personality prediction, all feature sections, TPD chart, and full report
4. Optionally type your own overall conclusion in the left panel

---

## 🏗️ Architecture

### System Pipeline

```
Raw Image → Preprocessing → Feature Extraction → CNN Inference → Conclusions → Web Report
```

### Dual-Stream CNN

```
Image (64×256×1) ──► Conv Block 1 (32)
                  ──► Conv Block 2 (64)       ──► GlobalAvgPool ──► Dense(256) ──┐
                  ──► Conv Block 3 (128)                                          │
                  ──► Conv Block 4 (256)                                          ├──► Dense(256)──► Dropout
                                                                                  │             ──► Dense(128)──► Dropout
HC Features (16) ──► Dense(64) ──► BN ──► Dropout ──► Dense(32) ──────────────┘             ──► [Writer: softmax N]
                                                                                                   [Personality: sigmoid 7]
```

### 9 Handwriting Features

| # | Feature | Method | Personality Link |
|---|---|---|---|
| 1 | Baseline direction | Linear regression on letter bottoms | Optimistic / Pessimistic / Balanced |
| 2 | Baseline regularity | Std deviation from regression line | Emotional stability |
| 3 | Slant angle | Hough line transform on Canny edges | Sociable / Logical / Introverted |
| 4 | T-bar position | Horizontal morphology above baseline | Self-esteem level |
| 5 | T-bar length | Median crossbar width | Enthusiasm / Drive |
| 6 | F-bar position | Short horizontal strokes above baseline | Idealistic / Practical / Materialistic |
| 7 | Z-bar strength | Middle-zone horizontal stroke ratio | Analytical vs Abstract thinking |
| 8 | Letter size | Mean bounding box height (normalised) | Extrovert vs Introvert |
| 9 | Spacing + Margins | Gap analysis + ink boundary detection | Independence / Social awareness |

### Training Configuration

```python
MAX_IMAGES          = 5000          # Images from IAM dataset
MIN_IMGS_PER_WRITER = 8             # Minimum per writer class
BATCH_SIZE          = 32
EPOCHS              = 100           # EarlyStopping will trigger earlier
learning_rate       = 3e-4          # Lower LR for stable validation
clipnorm            = 1.0           # Gradient clipping
label_smoothing     = 0.1           # Reduces overconfidence
loss_weights        = {writer: 0.3, personality: 1.0}
EarlyStopping       patience=15
ReduceLROnPlateau   factor=0.3, patience=6
```

### Results

| Metric | Value |
|---|---|
| Best validation accuracy (writer classification) | 77.2% |
| Best personality prediction MAE | 0.0396 |
| Training stopped at | Epoch 32 |
| Total system tests passed | 18 / 18 |

---

## 🌟 Novel Contribution: Temporal Personality Drift (TPD)

**No existing graphology system does this.**

TPD divides the handwriting image into **5 vertical windows** (left → right), treating the x-axis as a proxy for time. All 16 features are measured in each window, producing a **5×16 matrix** of feature values over time.

```
Window 1   Window 2   Window 3   Window 4   Window 5
  T1    →    T2    →    T3    →    T4    →    T5
[start of writing]                    [end of writing]
```

**Three derived metrics:**
- `drift_score = std(T1...T5)` — how much a feature changed
- `trend_slope` — direction: rising / falling / stable
- `stability_index = clip(1 - drift × 10, 0, 1)` — psychological consistency

**What TPD reveals that static methods cannot:**

| Feature rising during writing | Psychological meaning |
|---|---|
| Baseline rising | Optimism builds — motivated by progress |
| T-bar rising | Confidence grows during the task |
| Letter size rising | Social energy increases — writer opens up |
| Slant increasing | Emotional expressiveness grows over time |
| Spacing falling | Need for connection increases during writing |

---

## 📦 Dependencies

| Library | Version | What it does in this project |
|---|---|---|
| `tensorflow` | ≥ 2.13 | CNN model definition, training, and inference |
| `opencv-python-headless` | ≥ 4.8 | Image preprocessing, feature extraction, letter detection |
| `streamlit` | ≥ 1.32 | Web application framework — entire UI |
| `numpy` | ≥ 1.24 | Array operations, feature vector computation |
| `matplotlib` | ≥ 3.7 | TPD charts, radar chart, annotated image rendering |
| `Pillow` | ≥ 10.0 | Image file loading and format conversion |
| `scikit-learn` | ≥ 1.3 | Train/val/test splitting, label encoding, feature scaling |
| `seaborn` | ≥ 0.12 | Training curve visualisation in graphology_cnn.py |

---

## 🗂️ File Details

### `app.py` (1411 lines)
The Streamlit web application. Contains:
- Full preprocessing pipeline (copied from graphology_cnn.py for standalone operation)
- All 9 feature extractors
- `predict_personality()` — CNN inference OR rule-based fallback
- `build_overall_conclusion()` — generates the full personality report paragraph
- `conclude_*()` functions — one per feature, returns conclusion + pill + rule
- `annotated_fig()`, `tpd_chart()`, `radar_chart()` — matplotlib chart generators
- Complete dark-themed CSS (~180 lines) and HTML layout
- Streamlit UI with upload, analysis, and display sections

### `graphology_cnn.py` (985 lines)
The training script. Contains:
- `full_preprocess()` — 5-stage pipeline
- `detect_letters()` — connected component analysis
- All 9 `measure_*()` feature functions
- `extract_features()` — assembles 16-dim vector
- `compute_tpd()` — 5-window TPD analysis (returns 5 values)
- `build_model()` — dual-stream CNN architecture definition
- `get_callbacks()` — EarlyStopping + ReduceLROnPlateau + ModelCheckpoint
- `train_model()` — compiles and fits the model
- `load_dataset()` — IAM loader with MIN_IMGS_PER_WRITER filter
- `prepare_data()` — splits, scales, and encodes labels
- `test_on_folder()` — runs inference on a folder of test images
- `plot_training_curves()` — saves training_accuracy.png

### `conclusions.py` (740 lines)
The conclusions dictionary. Contains:
- `CONCLUSIONS` dict — 69 pre-written entries across 20 feature categories
- `get_conclusion(feature, case, sub_case)` — O(1) lookup function
- `build_all_conclusions()` — builds complete conclusions dict from all feature dicts
- Covers every possible measurement outcome for every feature

---

## 🔬 How the CNN Learns Personality

The CNN is trained on the **IAM Handwriting Database** to classify which of the ~100 writers wrote a given word image. In doing so, it learns visual representations of different handwriting styles — stroke pressure, letter formation, spatial layout — that encode personality-relevant information.

These learned visual representations are then combined with the explicitly measured graphological features in the dual-stream architecture. The merged representation is used to predict 7 personality trait scores (0.0 to 1.0) via a sigmoid output head.

**The personality labels** are derived from the 16 hand-crafted features through a `features_to_personality()` weight matrix, providing weak but structured supervision for the personality prediction task.

---

## ❓ Frequently Asked Questions

**Q: Does the app work without training the model?**
Yes. If `best_graphology_model.keras` is not found, the app automatically switches to rule-based personality prediction using a weight matrix. All feature extraction, TPD, and conclusions still work normally.

**Q: What kind of handwriting images work best?**
Clear photographs or scans of English handwriting on white paper, with at least 5–6 words. Avoid very small samples or images with heavy shadows.

**Q: Why does training stop before 100 epochs?**
`EarlyStopping(patience=15)` monitors validation loss and stops training when it has not improved for 15 consecutive epochs, then restores the best weights automatically.

**Q: Is graphology scientifically validated?**
The scientific validity of graphology as a personality predictor remains debated in academic literature. This project demonstrates a technical implementation using established graphological frameworks. The conclusions are based on traditional graphological rules, not clinical psychology.

**Q: Can I use this on handwriting in other languages?**
The model is trained on English (IAM dataset). Performance on non-Latin scripts has not been tested.

---

## 🔮 Future Work

- [ ] Transfer learning from pre-trained ResNet/EfficientNet backbone
- [ ] Deeper ANN personality head with residual connections
- [ ] Full-page paragraph images instead of word-level
- [ ] Personality-labelled training dataset from validated psychometric tests
- [ ] Empirical validation study for the TPD contribution
- [ ] Mobile app deployment (React Native / Flutter)
- [ ] Multi-language handwriting support

---

## 📚 References

- Marti & Bunke (2002). The IAM-database. *IJDAR* 5(1), 39-46.
- Klimoski & Rafaeli (1983). Inferring personal qualities through handwriting analysis. *JOP* 56(3).
- LeCun, Bengio & Hinton (2015). Deep learning. *Nature* 521, 436-444.
- He et al. (2016). Deep residual learning for image recognition. *CVPR 2016*.

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

Made as a college project demonstrating the intersection of computer vision, deep learning, and graphological science.

---

<div align="center">
⭐ If you found this project useful, please give it a star!
</div>
