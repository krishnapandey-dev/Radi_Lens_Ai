"""Real A4 PDF research report generator built with ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.api.schemas import AnalysisJobResponse, PatientRecord, ReportRecord
from backend.api.storage import StoredArtifactRecord


_MODEL_DISPLAY = {
    "davit_tiny": "DaViT-Tiny",
    "densenet121": "DenseNet121",
    "resnet18": "ResNet18",
    "vgg16": "VGG16",
}


def _safe_text(value: str | None) -> str:
    if not value:
        return "—"
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_analysis_pdf_report(
    *,
    output_path: Path,
    report: ReportRecord,
    job: AnalysisJobResponse,
    patient: PatientRecord | None,
    artifacts: list[StoredArtifactRecord],
) -> None:
    """Render an A4 PDF report strictly from stored backend records and artifacts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"RadiLens Research Report {report.report_id}",
        author="RadiLens V2 Research Engine",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RLTitle",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "RLH2",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#0369A1"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "RLBody",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    warn_style = ParagraphStyle(
        "RLWarn",
        parent=body_style,
        backColor=colors.HexColor("#FEF3C7"),
        borderColor=colors.HexColor("#D97706"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#78350F"),
    )

    story: list = []
    story.append(Paragraph("RadiLens — AI-Assisted Chest X-ray Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Report ID: <b>{_safe_text(report.report_id)}</b> &nbsp;|&nbsp; "
            f"Analysis ID: <b>{_safe_text(job.analysis_id)}</b> &nbsp;|&nbsp; "
            f"Status: <b>{_safe_text(job.job_status.replace('_', ' ').title())}</b>",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"Generated (UTC): {_safe_text(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'))} &nbsp;|&nbsp; "
            f"Analysis Completed (UTC): {_safe_text(job.completed_at or job.submitted_at)}",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>NOTICE:</b> AI-generated analysis, not a diagnosis. Not clinically validated. "
            "Please consult a qualified medical professional.",
            warn_style,
        )
    )

    # Patient Information Section (if applicable)
    story.append(Paragraph("1. Patient & Study Information", h2_style))
    if patient is not None:
        age_str = f"{patient.age_years} yrs" if patient.age_years is not None else patient.age_band
        gender_str = patient.gender or patient.sex
        p_rows = [
            ["Patient Name", patient.full_name or "—", "Patient ID", patient.patient_id],
            ["Age", age_str, "Gender", gender_str],
            ["Status", patient.status, "Linked Analyses", str(patient.analysis_count)],
        ]
        p_table = Table(p_rows, colWidths=[30 * mm, 58 * mm, 32 * mm, 58 * mm])
        p_table.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(p_table)
    else:
        story.append(Paragraph("Scope: Standalone analysis (no pseudonymous patient linked).", body_style))

    result = job.result
    if result is None:
        story.append(Paragraph("2. Analysis Result Status", h2_style))
        story.append(
            Paragraph(
                f"Inference result payload is unavailable (job_status={_safe_text(job.job_status)}, "
                f"error={_safe_text(job.error)}).",
                body_style,
            )
        )
        doc.build(story)
        return

    # Suitability & Pipeline Metadata
    story.append(Paragraph("2. Input Validation & Suitability Screening", h2_style))
    suit = result.suitability
    suit_text = (
        f"Outcome: <b>{_safe_text(suit.outcome.value)}</b> &nbsp;|&nbsp; "
        f"Permitted to Proceed: {suit.permitted_to_proceed} &nbsp;|&nbsp; "
        f"Method: {_safe_text(suit.assessment_method)} &nbsp;|&nbsp; "
        f"Verification Status: {_safe_text(suit.radiographic_verification_status)}"
        if suit
        else "Suitability assessment metadata unavailable."
    )
    story.append(Paragraph(suit_text, body_style))
    if suit and suit.reasons:
        story.append(Paragraph("Reasons: " + _safe_text("; ".join(suit.reasons)), body_style))

    # Visual Artifacts (normalized, segmentation overlay, XAI overlays/heatmaps)
    story.append(Paragraph("3. Radiograph, Segmentation & XAI Artifacts", h2_style))
    preferred_kinds = [
        "normalized_image",
        "segmentation_overlay",
        "xai_overlay",
        "xai_heatmap",
        "xai_positive_overlay",
        "xai_negative_overlay",
        "segmentation_combined_mask",
    ]
    selected_arts = sorted(
        [a for a in artifacts if a.file_path.is_file()],
        key=lambda a: (preferred_kinds.index(a.item.kind) if a.item.kind in preferred_kinds else 99),
    )[:6]

    if selected_arts:
        img_cells: list = []
        cap_cells: list = []
        rows: list = []
        for art in selected_arts:
            img_cells.append(RLImage(str(art.file_path), width=52 * mm, height=52 * mm, kind="proportional"))
            cap_cells.append(Paragraph(_safe_text(art.item.label), body_style))
            if len(img_cells) == 3:
                rows.append(img_cells)
                rows.append(cap_cells)
                img_cells = []
                cap_cells = []
        if img_cells:
            while len(img_cells) < 3:
                img_cells.append("")
                cap_cells.append("")
            rows.append(img_cells)
            rows.append(cap_cells)
        img_table = Table(rows, colWidths=[58 * mm, 58 * mm, 58 * mm])
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(img_table)
    else:
        story.append(Paragraph("No image artifacts were persisted or available for this analysis.", body_style))

    # Classifier Predictions Table
    primary_mid = "davit_tiny" if "davit_tiny" in result.predictions else (next(iter(result.predictions), None))
    primary_pred = result.predictions.get(primary_mid) if primary_mid else None
    if primary_pred is not None:
        story.append(Paragraph("4. Primary AI Assessment & Model Outputs", h2_style))
        p_label = (
            "Pneumonia suspected by AI"
            if primary_pred.predicted_class == "PNEUMONIA"
            else "No pneumonia detected by AI"
            if primary_pred.predicted_class == "NORMAL"
            else "Inconclusive AI assessment"
        )
        p_score_pct = f"{(primary_pred.pneumonia_probability or 0.0) * 100:.1f}%"
        n_score_pct = f"{(primary_pred.normal_probability or 0.0) * 100:.1f}%"
        story.append(
            Paragraph(
                f"Primary Assessment ({_safe_text(_MODEL_DISPLAY.get(primary_mid or '', primary_mid))}): "
                f"<b>{_safe_text(p_label)}</b> &nbsp;|&nbsp; "
                f"Pneumonia Model Score: <b>{p_score_pct}</b> &nbsp;|&nbsp; "
                f"Normal-Class Score: <b>{n_score_pct}</b>",
                body_style,
            )
        )
        story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("4. Model Outputs", h2_style))

    if result.predictions:
        pred_rows = [["Model", "Assessment", "Pneumonia Score", "Normal Score", "Threshold", "Input Used", "Latency (ms)"]]
        for mid, pred in result.predictions.items():
            pred_rows.append(
                [
                    _MODEL_DISPLAY.get(mid, mid),
                    pred.predicted_class or pred.status.upper(),
                    f"{pred.pneumonia_probability * 100:.1f}%" if pred.pneumonia_probability is not None else "—",
                    f"{pred.normal_probability * 100:.1f}%" if pred.normal_probability is not None else "—",
                    f"{pred.applied_threshold * 100:.0f}%"
                    if pred.applied_threshold is not None
                    else "—",
                    pred.actual_input_used,
                    f"{pred.latency_ms:.1f}" if pred.latency_ms is not None else "—",
                ]
            )
        pred_table = Table(
            pred_rows,
            colWidths=[24 * mm, 24 * mm, 25 * mm, 24 * mm, 32 * mm, 27 * mm, 22 * mm],
        )
        pred_table.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(pred_table)
    else:
        story.append(Paragraph("No classifier predictions executed for this analysis.", body_style))

    # Comparison & Regional / Severity Summary
    if result.comparison is not None:
        story.append(Paragraph("5. Multi-Model Comparison Summary", h2_style))
        comp = result.comparison
        spread = (
            f"[{comp.pneumonia_probability_min * 100:.1f}%, {comp.pneumonia_probability_max * 100:.1f}%]"
            if comp.pneumonia_probability_min is not None and comp.pneumonia_probability_max is not None
            else "Unavailable"
        )
        pneu_votes = comp.vote_counts.get("PNEUMONIA", 0)
        norm_votes = comp.vote_counts.get("NORMAL", 0)
        if comp.unanimous_agreement:
            agree_label = f"Unanimous Agreement ({pneu_votes} Pneumonia, {norm_votes} Normal)"
        elif pneu_votes == norm_votes and pneu_votes > 0:
            agree_label = f"{pneu_votes}–{norm_votes} Model Split (Models Disagreed)"
        else:
            agree_label = f"Partial Disagreement ({pneu_votes} Pneumonia, {norm_votes} Normal)"
        story.append(
            Paragraph(
                f"Model Agreement: <b>{_safe_text(agree_label)}</b> &nbsp;|&nbsp; "
                f"Score Range: {spread}",
                body_style,
            )
        )
        story.append(Paragraph(_safe_text(comp.note), body_style))

    story.append(Paragraph("6. Regional Lung Attention & RALE-Inspired Extent", h2_style))
    sev = result.severity
    rale_ext = sev.rale_inspired_extent if sev else None
    if rale_ext and rale_ext.status == "success" and rale_ext.total_extent_score is not None:
        rale_str = (
            f"{rale_ext.total_extent_score} / {rale_ext.max_extent_score} "
            f"({rale_ext.attention_extent_level or 'Experimental'})"
        )
        cov_str = (
            f"{rale_ext.overall_attention_coverage_percentage:.1f}%"
            if rale_ext.overall_attention_coverage_percentage is not None
            else "Unavailable"
        )
    elif sev and sev.rale_inspired_score_out_of_16 is not None:
        rale_str = f"{sev.rale_inspired_score_out_of_16:.1f} / 16 (Experimental)"
        cov_str = "Unavailable"
    else:
        rale_str = f"Unavailable ({_safe_text(rale_ext.unavailable_reason) if rale_ext and rale_ext.unavailable_reason else 'not computed'})"
        cov_str = "Unavailable"

    sev_cat = (
        sev.severity_category
        if sev and sev.severity_category and sev.severity_category != "UNAVAILABLE_EXPERIMENTAL"
        else "Unavailable (automated clinical severity grading is not validated)"
    )
    story.append(
        Paragraph(
            f"RALE-Inspired Attention Extent (0–16): <b>{_safe_text(rale_str)}</b> &nbsp;|&nbsp; "
            f"Pneumonia Attention Coverage: <b>{_safe_text(cov_str)}</b> &nbsp;|&nbsp; "
            f"Clinical Pneumonia Severity: <b>{_safe_text(sev_cat)}</b>",
            body_style,
        )
    )
    if rale_ext and rale_ext.status == "success":
        src_name = _MODEL_DISPLAY.get(rale_ext.source_classifier or "", rale_ext.source_classifier or "Primary")
        story.append(
            Paragraph(
                f"Extent Provenance: Source={_safe_text(src_name)}, Target={_safe_text(rale_ext.target_class)}, "
                f"Method=Grad-CAM, Threshold={rale_ext.attribution_threshold:.2f}, "
                f"Version={_safe_text(rale_ext.methodology_version)}. "
                f"{'Note: Models disagreed; reflects primary model only. ' if rale_ext.model_disagreement_present else ''}"
                f"{_safe_text(rale_ext.disclaimer)}",
                body_style,
            )
        )
        if rale_ext.regional_scores:
            reg_rows = [["Anatomical Region", "Highlighted / Total Pixels", "Attention Coverage", "Extent Points (0–4)"]]
            for r in rale_ext.regional_scores:
                reg_rows.append(
                    [
                        r.region_name,
                        f"{r.highlighted_pixels:,} / {r.total_pixels:,}",
                        f"{r.attention_coverage_percentage:.2f}%",
                        f"{r.extent_score} / 4",
                    ]
                )
            reg_table = Table(reg_rows, colWidths=[48 * mm, 50 * mm, 42 * mm, 38 * mm])
            reg_table.setStyle(
                TableStyle(
                    [
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ]
                )
            )
            story.append(Spacer(1, 4))
            story.append(reg_table)
            story.append(Spacer(1, 4))

    reg_exp = next(
        (
            e
            for e in result.explanations
            if e.model_id == primary_mid and e.regional_attribution and e.regional_attribution.status == "success"
        ),
        next((e for e in result.explanations if e.regional_attribution and e.regional_attribution.status == "success"), None),
    )
    if reg_exp and reg_exp.regional_attribution:
        reg = reg_exp.regional_attribution
        story.append(
            Paragraph(
                f"Regional AI Attention ({_safe_text(_MODEL_DISPLAY.get(reg.model_id, reg.model_id))} · "
                f"{_safe_text(reg.technique.value.upper())} · Target: {_safe_text(reg.explained_target_class)}): "
                f"Left Lung <b>{(reg.left_lung_contribution_fraction or 0.0) * 100:.1f}%</b> "
                f"(Upper {(reg.left_upper_contribution_fraction or 0.0) * 100:.1f}%, Lower {(reg.left_lower_contribution_fraction or 0.0) * 100:.1f}%), "
                f"Right Lung <b>{(reg.right_lung_contribution_fraction or 0.0) * 100:.1f}%</b> "
                f"(Upper {(reg.right_upper_contribution_fraction or 0.0) * 100:.1f}%, Lower {(reg.right_lower_contribution_fraction or 0.0) * 100:.1f}%). "
                f"Highest-attribution region: <b>{_safe_text(reg.highest_attribution_region)}</b>. "
                f"Inside lung masks: <b>{(reg.inside_lung_fraction or 0.0) * 100:.1f}%</b> vs Outside: <b>{(reg.outside_lung_fraction or 0.0) * 100:.1f}%</b>.",
                body_style,
            )
        )
        story.append(Paragraph(_safe_text(reg.disclaimer), body_style))

    if sev and sev.attribution_proxy is not None:
        proxy = sev.attribution_proxy
        story.append(
            Paragraph(
                f"Combined Lung Attention Coverage: <b>{proxy.attribution_lung_coverage_fraction * 100:.1f}%</b> "
                f"({_safe_text(_MODEL_DISPLAY.get(proxy.model_id, proxy.model_id))} · {_safe_text(proxy.technique.value.upper())} · target={_safe_text(proxy.target_class)}).",
                body_style,
            )
        )

    if result.explanations:
        prov_lines = [
            f"{e.model_id}/{e.technique.value}: target={e.explained_target_class}, "
            f"type={e.attribution_type}, provenance={e.preprocessing_provenance or 'unspecified'}"
            for e in result.explanations
        ]
        story.append(Paragraph("XAI Provenance: " + _safe_text(" | ".join(prov_lines)), body_style))

    if result.warnings or result.errors or job.error:
        story.append(Paragraph("7. Warnings, Errors & Limitations", h2_style))
        for warn in result.warnings:
            story.append(Paragraph(f"Warning: {_safe_text(warn)}", body_style))
        for err in result.errors:
            story.append(Paragraph(f"Error: {_safe_text(err)}", body_style))
        if job.error and job.error not in result.errors:
            story.append(Paragraph(f"Job Error: {_safe_text(job.error)}", body_style))

    doc.build(story)
