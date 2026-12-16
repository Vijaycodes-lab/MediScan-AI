"""Generate the formatted Word (.docx) project report for MediScan AI."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from src.config import REPORTS_DIR


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    for col_idx, h in enumerate(headers):
        cell = table.rows[0].cells[col_idx]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val


def build_project_report_docx(
    output_path: Path = REPORTS_DIR / "MediScan_AI_Project_Report.docx",
) -> Path:
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    title = doc.add_heading("MediScan AI — Skin Lesion Analysis & Triage Assistant", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Project Report (ISIC 2016 Task 3 Binary Classification | MobileNetV2 | FastAPI + ReportLab PDF)"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].italic = True

    disclaimer = doc.add_paragraph(
        "Medical & Research Disclaimer: MediScan AI is an educational and research prototype, "
        "NOT a clinically validated diagnostic tool. Automated predictions must never replace "
        "professional dermatological evaluation or be used to recommend medication or treatment."
    )
    disclaimer.runs[0].bold = True

    # 1. Problem Statement
    add_heading(doc, "1. Problem Statement", level=1)
    doc.add_paragraph(
        "Skin cancer, including melanoma, is among the most prevalent malignancies globally, yet timely "
        "clinical triage is frequently hindered by limited dermatologist availability, long specialist wait "
        "times, and visual overlap between benign nevi and early malignant lesions. Patients and non-specialists "
        "often lack an accessible educational pre-screening tool that provides risk signals paired with "
        "responsible medical caution."
    )
    doc.add_paragraph(
        "From a machine-learning perspective, public dermoscopy datasets such as ISIC 2016 Task 3 exhibit "
        "substantial class imbalance (727 benign vs. 173 malignant training images), causing standard unweighted "
        "classifiers to favor the majority benign class and miss malignant lesions unless imbalance-aware "
        "training and malignant-recall evaluation are applied."
    )

    # 2. Project Objective
    add_heading(doc, "2. Project Objective", level=1)
    objectives = [
        "Accept skin lesion images in JPG/JPEG format with strict file and image-integrity validation.",
        "Classify lesions into Benign vs. Malignant using a lightweight MobileNetV2 deep learning model trained strictly on ISIC 2016 Task 3 binary labels.",
        "Display prediction confidence percentages, probability breakdowns, and plain-language triage guidance with clear medical caution.",
        "Generate a downloadable PDF analysis report containing the uploaded lesion image, prediction, confidence score, timestamp, and disclaimer.",
        "Optimize training and inference for a standard Windows laptop (Intel Core i5 13th Gen, 16 GB RAM) with clean separation between training and deployment.",
    ]
    for item in objectives:
        doc.add_paragraph(item, style="List Bullet")

    # 3. Solution Description
    add_heading(doc, "3. Solution Description", level=1)
    doc.add_paragraph(
        "MediScan AI combines a verified PyTorch MobileNetV2 training pipeline with a cached FastAPI "
        "inference service, a responsive browser frontend, and a ReportLab PDF generator."
    )

    add_heading(doc, "3.1 Dataset Verification (ISIC 2016 Task 3)", level=2)
    doc.add_paragraph(
        "Before training, src/verify_dataset.py recursively inspected all 1,279 JPEG images and matched them "
        "1-to-1 against the official ISIC 2016 Task 3 binary ground-truth CSVs (excluding ISIC 2018 labels):"
    )
    add_table(
        doc,
        ["Split", "Images Matched", "Benign", "Malignant", "Missing / Corrupted / Duplicate"],
        [
            ["Training (Part 3 CSV)", "900 / 900", "727", "173", "0 / 0 / 0"],
            ["Held-Out Test (Part 3 CSV)", "379 / 379", "304", "75", "0 / 0 / 0"],
        ],
    )
    dist_img = REPORTS_DIR / "isic2016_class_distribution.png"
    if dist_img.exists():
        doc.add_paragraph()
        doc.add_picture(str(dist_img), width=Inches(5.5))
        cap = doc.add_paragraph("Figure 1: ISIC 2016 Task 3 binary class distribution across training (900) and test (379) splits.")
        cap.runs[0].italic = True

    add_heading(doc, "3.2 Preprocessing, Training & Evaluation", level=2)
    doc.add_paragraph(
        "Using training/preprocess.py, the 900 training images were split using a stratified 80/20 split "
        "(seed=42) into 720 training images (582 benign, 138 malignant) and 180 validation images (145 benign, "
        "35 malignant), keeping all 379 test images strictly held out. Lazy batch loading (batch size 32) avoids "
        "loading full-resolution JPEGs into RAM simultaneously. Training-only augmentation (flips, ±20° rotation, "
        "color jitter) and BCEWithLogitsLoss(pos_weight=4.2174) address class imbalance."
    )
    doc.add_paragraph(
        "ImageNet-pretrained MobileNetV2 (features[:10] frozen, fine-tuning features[10:] and a Dropout(0.3) + "
        "Linear(1280, 1) binary head) was trained with Adam (lr=2e-4) and early stopping (patience=4). Early "
        "stopping triggered at epoch 8 (7m 14s on CPU), saving the best checkpoint at Epoch 4 (models/best_model.pth, ~8.7 MB)."
    )
    add_table(
        doc,
        ["Split", "Samples", "Accuracy", "Malignant Precision", "Malignant Recall", "Benign Specificity", "Macro F1", "ROC-AUC", "Confusion Matrix [TN, FP; FN, TP]"],
        [
            ["Validation", "180", "77.22%", "0.4375", "0.6000", "0.8138", "0.6790", "0.7890", "[118, 27; 14, 21]"],
            ["Held-Out Test", "379", "74.41%", "0.4068", "0.6400", "0.7697", "0.6629", "0.7548", "[234, 70; 27, 48]"],
        ],
    )

    curves_img = REPORTS_DIR / "training_curves.png"
    if curves_img.exists():
        doc.add_paragraph()
        doc.add_picture(str(curves_img), width=Inches(6.2))
        cap = doc.add_paragraph("Figure 2: MobileNetV2 training/validation loss, accuracy, and malignant recall curves.")
        cap.runs[0].italic = True

    cm_img = REPORTS_DIR / "confusion_matrices.png"
    if cm_img.exists():
        doc.add_paragraph()
        doc.add_picture(str(cm_img), width=Inches(5.8))
        cap = doc.add_paragraph("Figure 3: Validation (180) and held-out test (379) confusion matrices.")
        cap.runs[0].italic = True

    add_heading(doc, "3.3 Web Application & PDF Report", level=2)
    doc.add_paragraph(
        "app.py exposes GET / (HTML triage UI), GET /health, POST /api/analyze (JPG/JPEG byte validation up to "
        "15 MB + cached MobileNetV2 inference), and GET /api/report/{report_id}/pdf (ReportLab PDF download "
        "embedding the uploaded image, prediction, confidence %, date, and medical disclaimer)."
    )

    # 4. Application Working, Verified Output & Screenshots
    add_heading(doc, "4. Application Working, Verified Outputs & Screenshots", level=1)
    doc.add_paragraph(
        "Automated Chrome DevTools UI screenshots could not be captured directly because Chrome remote debugging "
        "is not currently enabled on this machine (DevToolsActivePort file missing). Below are the verified live "
        "server outputs, test suite results, and analytical figures observed from the running application at "
        "http://127.0.0.1:8505."
    )
    doc.add_paragraph("Verified Live Server Endpoints & Observed Output (ISIC_0000003.jpg):", style="List Bullet")
    doc.add_paragraph(
        "GET /health -> 200 OK | architecture: mobilenet_v2 | model_loaded: True | best_epoch: 4\n"
        "POST /api/analyze (ISIC_0000003.jpg, 1022x767) -> 200 OK:\n"
        "  predicted_class: Malignant | confidence_percent: 64.28% | benign_probability: 0.3572 | "
        "malignant_probability: 0.6428\n"
        "  risk_level: High Attention — Dermatologist Evaluation Recommended\n"
        "GET /api/report/224963f3dd13/pdf -> 200 OK | Content-Type: application/pdf | 19,424 bytes (%PDF-)\n"
        "Automated Unit & Integration Tests (python -m unittest discover -s tests -v): 9/9 passed in 4.861s."
    )
    doc.add_paragraph(
        "[Browser UI Screenshot Placeholder: To insert live Chrome screenshots automatically, enable remote "
        "debugging in Chrome at chrome://inspect/#remote-debugging, or paste screenshots captured from "
        "http://127.0.0.1:8505 covering: (1) Image Upload & Preview, (2) Results & Triage Dashboard, "
        "(3) Downloaded PDF Report.]"
    )

    # 5. Open Source Code Link
    add_heading(doc, "5. Open Source Code Link", level=1)
    doc.add_paragraph(
        "The project has been initialized and committed locally on Git branch 'main' (commit d743b81, 38 tracked "
        "files, with raw dataset/ files excluded via .gitignore). Because GitHub CLI (gh) and remote GitHub "
        "credentials are not configured in this environment, the repository has not yet been pushed to a remote URL."
    )
    doc.add_paragraph(
        "Push to GitHub with:\n"
        "  git remote add origin https://github.com/<your-username>/MediscanAI.git\n"
        "  git push -u origin main"
    )

    # 6. Future Scope
    add_heading(doc, "6. Future Scope", level=1)
    future_items = [
        "Decision Threshold & Probability Calibration: Tune operating thresholds on the validation ROC curve to further prioritize malignant recall and calibrate predicted confidence scores.",
        "Visual Explainability (Grad-CAM): Render lesion saliency heatmaps in the dashboard and PDF reports to highlight regions driving predictions.",
        "Image Quality & Out-of-Distribution Filtering: Detect blurry, poorly lit, or non-skin images prior to inference.",
        "Multi-Center & Multi-Class Expansion: Train and validate across larger, skin-tone-diverse datasets (ISIC 2018/2019/2020) and support multi-class lesion subtypes.",
        "Containerized Cloud Deployment: Package app.py and models/best_model.pth in a slim Docker image for reproducible cloud hosting.",
    ]
    for item in future_items:
        doc.add_paragraph(item, style="List Bullet")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_project_report_docx()
    print("Generated:", out, "Bytes:", out.stat().st_size)
