# ECG ABNORMALITY DETECTION USING DEEP LEARNING

## Project Overview

A research-grade deep learning pipeline for automated cardiac abnormality screening from ECG signals, built for end-to-end signal preprocessing, multi-architecture benchmarking, explainable AI (1D Grad-CAM), and interactive clinical-style visualization via Streamlit.

### Key Capabilities
- **Real Clinical Dataset:** PhysioNet **MIT-BIH Arrhythmia Database** (`mitdb`, 48 two-channel 360 Hz recordings, **109,451** segmented heartbeats).
- **Signal Preprocessing:** 50 Hz IIR Notch filter + 0.5–40 Hz Butterworth Band-pass filter + per-beat z-score normalization.
- **5 Deep Learning Models:** 1D-CNN, Bi-LSTM, CNN-LSTM, ResNet-1D, and **SE-ResNet + BiGRU (Final)**.
- **Strict Anti-Leakage Evaluation:** Stratified 70% Train (`76,615`) / 15% Validation (`16,418`) / 15% Independent Test (`16,418`).
- **Explainability:** 1D Grad-CAM morphological attention overlays highlighting P-wave, QRS complex, and ST-T segments.
- **6-Page Interactive Streamlit Dashboard:** Dark navy/cyan theme with CSV upload, live filtering, model benchmarking, and downloadable JSON diagnostic reports.

---

## Genuine Experimental Results (Independent Test Set: 16,418 Beats)

| Model | Accuracy | Precision | Recall | F1-Score | Sensitivity | Specificity | ROC-AUC | Train Time (s) | Pred Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN | 97.45% | 92.34% | 92.90% | 92.62% | 92.90% | 98.40% | 0.9899 | 258.2 | 0.966 |
| Bi-LSTM | 95.95% | 85.20% | 92.58% | 88.73% | 92.58% | 96.65% | 0.9811 | 1943.9 | 16.948 |
| CNN-LSTM | 98.71% | 94.46% | 98.27% | 96.33% | 98.27% | 98.80% | 0.9985 | 887.5 | 4.952 |
| ResNet-1D | 99.16% | 96.57% | 98.62% | 97.59% | 98.62% | 99.27% | 0.9995 | 9207.0 | 5.900 |
| **SE-ResNet + BiGRU (Final)** | **99.38%** | **97.93%** | **98.48%** | **98.20%** | **98.48%** | **99.57%** | **0.9991** | **619.1** | **5.208** |

---

## Repository Structure
```
ECG-Abnormality-Detection-Using-Deep-Learning/
├─ app.py                   # Page 1: Dashboard
├─ pages/
│   ├─ 02_ECG_Analysis.py   # Preprocessing, FFT & feature extraction
│   ├─ 03_Prediction.py     # CSV upload, inference & JSON report export
│   ├─ 04_Model_Comparison.py # Metrics table, ROC curves, confusion matrices
│   ├─ 05_Explainability.py # 1D Grad-CAM attention visualization
│   └─ 06_About.py          # Dataset & architecture documentation
├─ data/
│   ├─ loader.py            # MIT-BIH beat extraction & stratified split
│   ├─ sample_normal.csv    # Ready-to-test Normal ECG beat CSV
│   └─ sample_abnormal.csv  # Ready-to-test Abnormal ECG beat CSV
├─ preprocessing/filters.py # Notch + Band-pass + Normalization
├─ models/                  # cnn.py, lstm.py, cnn_lstm.py, resnet1d.py, final_model.py
├─ utils/                   # gradcam.py, csv_handler.py, ui_theme.py
├─ results/                 # JSON evaluation logs & comparison_report.md
├─ tests/test_pipeline.py   # Automated unit tests
├─ train.py
├─ evaluate.py
└─ requirements.txt
```

## Quick Start
```bash
pip install -r requirements.txt
python -m data.loader
python train.py --model final --epochs 6 --batch-size 256
python evaluate.py --model all
streamlit run app.py
```
