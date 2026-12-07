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
    story.append(Paragraph("RadiLens V2 — Research Report (RESEARCH USE ONLY)", title_style))
    story.append(
        Paragraph(
            f"Report ID: <b>{_safe_text(report.report_id)}</b> &nbsp;|&nbsp; "
            f"Analysis ID: <b>{_safe_text(job.analysis_id)}</b> &nbsp;|&nbsp; "
            f"Job Status: <b>{_safe_text(job.job_status.upper())}</b>",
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
            "<b>RESEARCH USE ONLY DISCLAIMER:</b> RadiLens V2 is a research-stage decision-support prototype. "
            "Model probabilities are uncalibrated raw scores and must not be equated with clinical certainty. "
            "XAI heatmaps are post-hoc model attributions, not confirmed lesion boundaries. Experimental coverage "
            "proxies are not validated RALE or clinical severity scores.",
            warn_style,
        )
    )

    # Pseudonymous Patient Section (if applicable)
    story.append(Paragraph("1. Study Scope & Pseudonymous Metadata", h2_style))
    if patient is not None:
        p_rows = [
            ["Patient ID", patient.patient_id, "Status", patient.status],
            ["Age Band", patient.age_band, "Sex", patient.sex],
            ["Cohort", patient.cohort or "Unassigned", "Linked Analyses", str(patient.analysis_count)],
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
    story.append(Paragraph("4. Model Outputs (Raw Uncalibrated Probabilities)", h2_style))
    if result.predictions:
        pred_rows = [["Model", "Class", "P(PNEUMONIA)", "P(NORMAL)", "Threshold", "Input Used", "Latency (ms)"]]
        for mid, pred in result.predictions.items():
            pred_rows.append(
                [
                    mid,
                    pred.predicted_class or pred.status.upper(),
                    f"{pred.pneumonia_probability:.4f}" if pred.pneumonia_probability is not None else "—",
                    f"{pred.normal_probability:.4f}" if pred.normal_probability is not None else "—",
                    f"{pred.applied_threshold:.2f} ({pred.threshold_source or 'default'})"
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

    # Comparison & Experimental Proxy
    if result.comparison is not None:
        story.append(Paragraph("5. Multi-Model Comparison Summary", h2_style))
        comp = result.comparison
        spread = (
            f"[{comp.pneumonia_probability_min:.4f}, {comp.pneumonia_probability_max:.4f}]"
            if comp.pneumonia_probability_min is not None and comp.pneumonia_probability_max is not None
            else "Unavailable"
        )
        story.append(
            Paragraph(
                f"Unanimous Agreement: <b>{comp.unanimous_agreement}</b> &nbsp;|&nbsp; "
                f"Consensus Vote: {_safe_text(comp.consensus_prediction)} &nbsp;|&nbsp; "
                f"P(PNEUMONIA) Range: {spread}",
                body_style,
            )
        )
        story.append(Paragraph(_safe_text(comp.note), body_style))

    story.append(Paragraph("6. Experimental Attribution Coverage & Provenance", h2_style))
    sev = result.severity
    if sev and sev.attribution_proxy is not None:
        proxy = sev.attribution_proxy
        story.append(
            Paragraph(
                f"Attribution lung coverage proxy: <b>{proxy.attribution_lung_coverage_fraction * 100:.2f}%</b> "
                f"(model={_safe_text(proxy.model_id)}, technique={_safe_text(proxy.technique.value)}, "
                f"target={_safe_text(proxy.target_class)}, threshold={proxy.threshold:.2f}). "
                f"{_safe_text(proxy.disclaimer)}",
                body_style,
            )
        )
    else:
        story.append(
            Paragraph(
                "Experimental attribution coverage proxy: Unavailable (clinical severity / RALE scoring: Not Validated).",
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
