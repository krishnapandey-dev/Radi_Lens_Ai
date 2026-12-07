"""Focused tests for V3 automatic upload validation and regional lung attribution."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from backend.ml.pipeline import RadiLensPipeline
from backend.ml.regional_attribution import compute_regional_lung_attribution
from backend.schemas import SpatialTransform, XAITechnique


def _sample_transform(w: int = 100, h: int = 100) -> SpatialTransform:
    return SpatialTransform(
        encoded_width=w,
        encoded_height=h,
        exif_transposed=False,
        normalized_width=w,
        normalized_height=h,
        resize_strategy="direct_bilinear",
        resized_width=w,
        resized_height=h,
        scale_x=1.0,
        scale_y=1.0,
        crop_box=(0, 0, w, h),
        padding_box=(0, 0, 0, 0),
        classifier_width=w,
        classifier_height=h,
        observed_region_in_normalized=(0.0, 0.0, float(w), float(h)),
        observed_area_fraction=1.0,
    )


def test_regional_lung_attribution_math_and_signed_separation():
    h, w = 100, 100
    # Radiological convention: patient's right lung on image left (x < 50), patient's left lung on image right (x >= 50)
    right_mask = np.zeros((h, w), dtype=np.uint8)
    left_mask = np.zeros((h, w), dtype=np.uint8)
    right_mask[10:90, 10:45] = 1
    left_mask[10:90, 55:90] = 1

    # Raw signed attribution map (e.g. LIME/SHAP):
    # Strongest positive evidence in Left Lower (y >= 50, x >= 55)
    # Negative evidence in Right Upper (y < 50, x < 45)
    # Some outside-lung positive evidence in corner (0:10, 0:10)
    raw = np.zeros((h, w), dtype=np.float32)
    raw[55:85, 60:85] = 2.0   # Left Lower positive
    raw[15:40, 15:40] = -1.5  # Right Upper negative
    raw[15:40, 60:85] = 0.5   # Left Upper positive
    raw[0:5, 0:5] = 1.0       # Outside lung positive

    res = compute_regional_lung_attribution(
        left_mask=left_mask,
        right_mask=right_mask,
        raw_attribution_map=raw,
        transform=_sample_transform(w, h),
        model_id="davit_tiny",
        technique=XAITechnique.SHAP,
        explained_target_class="PNEUMONIA",
        attribution_type="signed_contribution",
    )

    assert res.status == "success"
    assert res.highest_attribution_region == "Left Lower Lung"
    assert abs((res.left_lung_contribution_fraction or 0.0) + (res.right_lung_contribution_fraction or 0.0) - 1.0) < 1e-4
    q_sum = (
        (res.left_upper_contribution_fraction or 0.0)
        + (res.left_lower_contribution_fraction or 0.0)
        + (res.right_upper_contribution_fraction or 0.0)
        + (res.right_lower_contribution_fraction or 0.0)
    )
    assert abs(q_sum - 1.0) < 1e-4
    assert abs((res.inside_lung_fraction or 0.0) + (res.outside_lung_fraction or 0.0) - 1.0) < 1e-4
    assert res.has_negative_evidence is True
    assert (res.right_lung_negative_fraction or 0.0) > 0.99


def test_regional_lung_attribution_handles_missing_and_zero():
    missing = compute_regional_lung_attribution(
        left_mask=None,
        right_mask=None,
        raw_attribution_map=np.ones((10, 10), dtype=np.float32),
        transform=_sample_transform(10, 10),
        model_id="resnet18",
        technique=XAITechnique.GRADCAM,
        explained_target_class="NORMAL",
        attribution_type="non_negative_activation",
    )
    assert missing.status == "unavailable"

    mask = np.ones((20, 20), dtype=np.uint8)
    zero = compute_regional_lung_attribution(
        left_mask=mask,
        right_mask=np.zeros((20, 20), dtype=np.uint8),
        raw_attribution_map=np.zeros((20, 20), dtype=np.float32),
        transform=_sample_transform(20, 20),
        model_id="resnet18",
        technique=XAITechnique.GRADCAM,
        explained_target_class="NORMAL",
        attribution_type="non_negative_activation",
    )
    assert zero.status == "unavailable"


def test_auto_upload_validation_accepts_frontal_cxr_and_rejects_negatives():
    pipeline = RadiLensPipeline()

    # 1. Real frontal CXR -> auto_accepted
    cxr_path = Path("data/public_eval/00000001_000.png")
    raw_bytes = cxr_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    cxr_img = Image.open(io.BytesIO(raw_bytes))
    accepted = pipeline.validate_uploaded_image(cxr_img, sha256=sha)
    assert accepted.accepted is True
    assert accepted.review_status == "auto_accepted"
    assert accepted.validated_sha256 == sha

    # 2. Color photograph -> auto_rejected
    color_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    color_arr[:, :, 0] = 220
    color_arr[:, :, 1] = 80
    color_arr[:, :, 2] = 40
    color_res = pipeline.validate_uploaded_image(Image.fromarray(color_arr, mode="RGB"), sha256="a" * 64)
    assert color_res.accepted is False
    assert color_res.review_status == "auto_rejected"

    # 3. Synthetic grayscale non-CXR pattern -> auto_rejected
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:256, 0:256]
    synth_gray = np.clip(128 + 60 * np.sin(xx / 20.0) * np.cos(yy / 20.0) + rng.normal(0, 10, (256, 256)), 0, 255).astype(np.uint8)
    gray_res = pipeline.validate_uploaded_image(Image.fromarray(synth_gray, mode="L"), sha256="b" * 64)
    assert gray_res.accepted is False
    assert gray_res.review_status == "auto_rejected"


def test_generated_patient_id_creation_editing_and_linkage_in_postgres():
    import os
    import uuid
    from dotenv import load_dotenv
    from backend.api.postgres_store import PostgresStateStore
    from backend.api.schemas import AnalysisJobResponse, PatientCreateRequest, PatientUpdateRequest
    from backend.api.storage import StoredUploadRecord

    load_dotenv(".env")
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return

    store = PostgresStateStore(dsn)
    uid = f"test-patient-{uuid.uuid4().hex[:8]}"
    try:
        store.ensure_user_profile(user_id=uid, email=f"{uid}@example.com")
        created = store.create_patient(
            uid,
            PatientCreateRequest(
                full_name="Aarav Sharma",
                age_years=42,
                gender="Male",
                age_band="42 yrs",
                sex="M",
            ),
        )
        assert created.patient_id.startswith("PT-")
        assert created.full_name == "Aarav Sharma"
        assert created.age_years == 42
        assert created.gender == "Male"

        updated = store.update_patient(
            uid,
            created.patient_id,
            PatientUpdateRequest(
                full_name="Aarav R. Sharma",
                age_years=43,
                gender="Male",
            ),
        )
        assert updated is not None
        assert updated.full_name == "Aarav R. Sharma"
        assert updated.age_years == 43

        up = StoredUploadRecord(
            upload_id=f"upl_{uuid.uuid4().hex[:10]}",
            user_id=uid,
            original_filename="cxr.png",
            stored_path=Path("uploads/test/cxr.png"),
            storage_provider="r2",
            detected_format="PNG",
            width=512,
            height=512,
            size_bytes=1024,
            sha256="c" * 64,
            content_type="image/png",
            review_status="auto_accepted",
            reviewed_sha256="c" * 64,
            validation_source="auto_policy",
            validation_method="cxr_auto_validation_v1",
            validation_policy_version="2026-12-08.v1",
        )
        store.save_upload(uid, up)
        job = AnalysisJobResponse(
            analysis_id=f"anl_{uuid.uuid4().hex[:10]}",
            upload_id=up.upload_id,
            patient_id=created.patient_id,
            job_status="queued",
            progress_pct=5,
            progress_stage="Preparing your X-ray",
        )
        store.create_job(uid, job)
        fetched_job = store.get_job(uid, job.analysis_id)
        assert fetched_job is not None
        assert fetched_job.patient_id == created.patient_id
    finally:
        with store._pool.connection() as conn:
            with conn.transaction():
                conn.execute("DELETE FROM public.analysis_jobs WHERE user_id = %s", (uid,))
                conn.execute("DELETE FROM public.uploads WHERE user_id = %s", (uid,))
                conn.execute("DELETE FROM public.patients WHERE user_id = %s", (uid,))
                conn.execute("DELETE FROM public.activity_history WHERE user_id = %s", (uid,))
                conn.execute("DELETE FROM public.notifications WHERE user_id = %s", (uid,))
                conn.execute("DELETE FROM public.user_profiles WHERE user_id = %s", (uid,))
        store.close()


def test_rale_inspired_extent_thresholds_boundaries_and_guards():
    from backend.ml.severity import (
        categorize_attention_extent,
        compute_rale_inspired_attribution_extent,
        score_region_extent,
    )

    # Exact threshold boundaries
    assert score_region_extent(0.0) == 0
    assert score_region_extent(0.01) == 1
    assert score_region_extent(24.99) == 1
    assert score_region_extent(25.0) == 2
    assert score_region_extent(49.99) == 2
    assert score_region_extent(50.0) == 3
    assert score_region_extent(75.0) == 3
    assert score_region_extent(75.01) == 4
    assert score_region_extent(100.0) == 4

    assert categorize_attention_extent(0.0) == "No positive attention coverage"
    assert categorize_attention_extent(0.1) == "Low"
    assert categorize_attention_extent(24.99) == "Low"
    assert categorize_attention_extent(25.0) == "Moderate"
    assert categorize_attention_extent(49.99) == "Moderate"
    assert categorize_attention_extent(50.0) == "High"

    # Deterministic 100x100 lung masks: 4 regions of 20x20 = 400 pixels each
    h, w = 100, 100
    right_mask = np.zeros((h, w), dtype=np.uint8)
    left_mask = np.zeros((h, w), dtype=np.uint8)
    right_mask[10:50, 10:30] = 1   # y in 10..49 -> midpoint 29.5 -> upper (10..29)=20x20, lower (30..49)=20x20
    left_mask[10:50, 70:90] = 1    # same: upper 20x20, lower 20x20

    raw = np.zeros((h, w), dtype=np.float32)
    # Right Upper (10:30, 10:30): 0% highlighted -> 0 pts
    # Right Lower (30:50, 10:30): 10% highlighted (40 px) -> 1 pt
    raw[30:32, 10:30] = 1.0
    # Left Upper (10:30, 70:90): 50% highlighted (200 px) -> 3 pts
    raw[10:20, 70:90] = 1.0
    # Left Lower (30:50, 70:90): 80% highlighted (320 px) -> 4 pts
    raw[30:46, 70:90] = 1.0

    ext = compute_rale_inspired_attribution_extent(
        left_mask=left_mask,
        right_mask=right_mask,
        raw_attribution_map=raw,
        transform=_sample_transform(w, h),
        model_id="davit_tiny",
        explained_target_class="PNEUMONIA",
        segmentation_status="success",
        threshold=0.5,
        model_disagreement_present=True,
    )
    assert ext.status == "success"
    assert ext.total_extent_score == 8  # 0 + 1 + 3 + 4
    assert ext.overall_attention_coverage_percentage == 35.0  # (0+40+200+320)/1600 = 35%
    assert ext.attention_extent_level == "Moderate"
    assert ext.model_disagreement_present is True
    assert ext.source_classifier == "davit_tiny"

    # NORMAL-target explanation must be rejected
    normal_ext = compute_rale_inspired_attribution_extent(
        left_mask=left_mask,
        right_mask=right_mask,
        raw_attribution_map=raw,
        transform=_sample_transform(w, h),
        model_id="davit_tiny",
        explained_target_class="NORMAL",
    )
    assert normal_ext.status == "unavailable"

    # Zero attribution -> unavailable
    zero_ext = compute_rale_inspired_attribution_extent(
        left_mask=left_mask,
        right_mask=right_mask,
        raw_attribution_map=np.zeros((h, w), dtype=np.float32),
        transform=_sample_transform(w, h),
        model_id="davit_tiny",
        explained_target_class="PNEUMONIA",
    )
    assert zero_ext.status == "unavailable"

    # Missing/degraded mask -> unavailable
    degraded_ext = compute_rale_inspired_attribution_extent(
        left_mask=None,
        right_mask=right_mask,
        raw_attribution_map=raw,
        transform=_sample_transform(w, h),
        model_id="davit_tiny",
        explained_target_class="PNEUMONIA",
        segmentation_status="degraded",
    )
    assert degraded_ext.status == "unavailable"
