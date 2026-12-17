"""Downloadable PDF report generator for MediScan AI lesion analyses."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_analysis_pdf(
    image: Image.Image,
    analysis: dict[str, Any],
) -> bytes:
    """Render a structured PDF report with uploaded image, prediction, confidence, and disclaimer."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="MediScan AI Skin Lesion Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MediScanTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "MediScanSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "MediScanSection",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "MediScanBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
    )
    caution_style = ParagraphStyle(
        "MediScanCaution",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#7f1d1d"),
    )

    story: list[Any] = []
    story.append(Paragraph("MediScan AI — Skin Lesion Analysis &amp; Triage Report", title_style))
    generated_at = analysis.get("analyzed_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = analysis.get("report_id", "N/A")
    filename = analysis.get("filename", "uploaded_lesion.jpg")
    story.append(
        Paragraph(
            f"Report ID: <b>{report_id}</b> &nbsp;|&nbsp; Date: <b>{generated_at}</b> &nbsp;|&nbsp; File: <b>{filename}</b>",
            subtitle_style,
        )
    )

    # Embed a clean RGB thumbnail in the PDF buffer.
    thumb_buf = io.BytesIO()
    rgb_thumb = image.convert("RGB")
    rgb_thumb.thumbnail((320, 320))
    rgb_thumb.save(thumb_buf, format="JPEG", quality=88)
    rgb_thumb.close()
    thumb_buf.seek(0)
    rl_img = RLImage(thumb_buf, width=2.4 * inch, height=2.4 * inch, kind="proportional")

    predicted_class = str(analysis.get("predicted_class", "Unknown"))
    confidence_pct = float(analysis.get("confidence_percent", 0.0))
    benign_pct = float(analysis.get("benign_probability", 0.0)) * 100.0
    malignant_pct = float(analysis.get("malignant_probability", 0.0)) * 100.0
    model_info = analysis.get("model_info", {})
    arch = model_info.get("architecture", "MobileNetV2")
    dataset_name = model_info.get("dataset", "ISIC 2016 Task 3")

    summary_rows = [
        ["Predicted Category", predicted_class],
        ["Prediction Confidence", f"{confidence_pct:.2f}%"],
        ["Benign Score", f"{benign_pct:.2f}%"],
        ["Malignant Score", f"{malignant_pct:.2f}%"],
        ["Model Architecture", f"{arch} ({dataset_name})"],
    ]
    summary_table = Table(summary_rows, colWidths=[1.85 * inch, 2.35 * inch])
    badge_bg = (
        colors.HexColor("#fee2e2")
        if predicted_class.lower() == "malignant"
        else colors.HexColor("#dcfce7")
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), badge_bg),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )

    layout_table = Table([[rl_img, summary_table]], colWidths=[2.65 * inch, 4.35 * inch])
    layout_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(layout_table)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Triage Guidance &amp; Plain-Language Summary", section_style))
    story.append(Paragraph(str(analysis.get("summary_text", "")), body_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(str(analysis.get("triage_recommendation", "")), body_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Medical Caution &amp; Research Disclaimer", section_style))
    disclaimer = str(
        analysis.get(
            "disclaimer",
            "IMPORTANT: MediScan AI is an educational and research prototype, NOT a clinically validated "
            "diagnostic tool. This automated prediction is not a medical diagnosis and must not be used "
            "to prescribe medication, select treatment, or delay seeking care. Always consult a qualified "
            "dermatologist or healthcare professional for clinical examination of any skin lesion.",
        )
    )
    caution_box = Table([[Paragraph(disclaimer, caution_style)]], colWidths=[7.0 * inch])
    caution_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#ef4444")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(caution_box)

    doc.build(story)
    return buffer.getvalue()
