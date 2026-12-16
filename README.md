# MediScan AI — Skin Lesion Analysis & Triage Assistant

Educational and research prototype for binary skin lesion classification (**Benign** vs. **Malignant**) using **MobileNetV2** transfer learning on the **ISIC 2016 Task 3** dataset, paired with a FastAPI web application and downloadable PDF report generator.

> **Disclaimer:** MediScan AI is an educational and research prototype, **not** a clinically validated diagnostic tool. AI predictions do not constitute a medical diagnosis and must never be used to recommend treatment or replace professional dermatological examination.

---

## Project Structure

```text
MediscanAI/
├── app.py                     # FastAPI web application & PDF report endpoints
├── requirements.txt           # Lightweight CPU-friendly Python dependencies
├── README.md
├── dataset/                   # Raw ISIC 2016 Task 3 dataset (read-only)
│   ├── ISBI2016_ISIC_Part1_Training_Data/
│   ├── ISBI2016_ISIC_Part1_Test_Data/
│   ├── ISBI2016_ISIC_Part3_Training_GroundTruth.csv
│   └── ISBI2016_ISIC_Part3_Test_GroundTruth.csv
├── models/
│   └── best_model.pth         # Trained MobileNetV2 binary checkpoint (~8.7 MB)
├── training/
│   ├── preprocess.py          # 224x224 RGB preprocessing, stratified splits, augmentation
│   ├── model.py               # MobileNetV2 ImageNet transfer-learning architecture
│   ├── train.py               # BCEWithLogitsLoss (pos_weight), Adam, early stopping
│   └── evaluate.py            # Validation & held-out test metrics + confusion matrices
├── src/
│   ├── config.py              # Central workspace paths & constants
│   ├── verify_dataset.py      # Recursive JPG verification & ISIC 2016 CSV alignment
│   ├── inference_service.py   # Cached MobileNetV2 inference, validation & triage logic
│   ├── pdf_report.py          # ReportLab PDF generator with embedded lesion preview
│   ├── preprocess.py          # Feature extraction pipeline (legacy/tabular support)
│   ├── unsupervised_analysis.py
│   ├── train.py
│   └── predict.py
├── templates/
│   └── index.html             # Upload, preview, triage dashboard, PDF download UI
├── static/
│   ├── styles.css
│   └── app.js
├── reports/                   # Verification reports, training curves, evaluation metrics
└── tests/
    ├── test_pipeline.py
    └── test_mediscan_app.py
```

---

## Setup & Execution (Windows / VS Code)

1. **Install dependencies (CPU PyTorch + web/PDF stack):**
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

2. **Verify the ISIC 2016 Task 3 dataset:**
   ```powershell
   python -m src.verify_dataset
   ```

3. **Train MobileNetV2 (uses `models/best_model.pth` via early stopping):**
   ```powershell
   python -m training.train --epochs 12 --batch-size 32 --lr 2e-4 --patience 4
   ```

4. **Evaluate separately on validation and held-out test sets:**
   ```powershell
   python -m training.evaluate
   ```

5. **Run the MediScan AI Web Application:**
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

6. **Run the test suite:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Deployment Guide

- **Separation of training & inference:** Only `app.py`, `src/`, `training/model.py`, `training/preprocess.py`, `templates/`, `static/`, and `models/best_model.pth` (~8.7 MB) are required in production. Do not bundle `dataset/` or `data/` in deployment images.
- **Environment variables:**
  - `MEDISCAN_MODEL_PATH` (optional): Override path to `best_model.pth` (defaults to `models/best_model.pth`).
  - `PORT` (optional): Port used by your hosting provider, e.g.:
    ```powershell
    uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
    ```
- **Memory & latency:** Using `--workers 1` keeps one MobileNetV2 instance (~8.7 MB checkpoint) cached in memory for low RAM usage on 16 GB or cloud-free-tier instances.
