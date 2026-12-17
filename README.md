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
│   ├── best_model.pth         # Trained MobileNetV2 binary checkpoint (~8.7 MB)
│   └── domain_gate.pt         # Frozen ImageNet fp16 features + ISIC centroids (~4.5 MB)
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

1. **Install dependencies:**
   - **Production / Render inference only (lightweight CPU stack):**
     ```powershell
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install -r requirements.txt
     ```
   - **Local training, evaluation, and full test suite:**
     ```powershell
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     pip install -r requirements-dev.txt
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

## Deployment Guide (Render / Cloud)

- **Separation of training & inference:** `app.py` uses standalone CPU PyTorch (`src/mobilenetv2_arch.py` + `src/inference_service.py`) and never imports `training/`, `torchvision`, `pandas`, `scikit-learn`, `scipy`, `opencv-python`, or `matplotlib` at startup.
- **Render Build Command:**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
  ```
- **Render Start Command:**
  ```bash
  uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1
  ```
- **Environment variables:**
  - `MEDISCAN_MODEL_PATH` (optional): Override path to `best_model.pth` (defaults to `models/best_model.pth`).
  - `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` (recommended on 512 MB instances).
- **Memory note:** Using `--workers 1` keeps one MobileNetV2 instance (~8.7 MB checkpoint) cached in memory without duplicating the PyTorch runtime across workers. On Windows, measured Working Set drops from ~491 MB to ~245–270 MB after optimization; on Linux (Render Free, 512 MB hard limit), PyTorch CPU RSS typically runs ~260–340 MB depending on allocator arenas, so `workers=1` and CPU-only `torch` are essential.
