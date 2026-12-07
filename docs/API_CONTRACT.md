# RadiLens V2 — Core AI API Contract (`/api/v1`)

> **Scope:** Phase 3.1 local FastAPI REST interface exposing `backend.ml.pipeline.RadiLensPipeline`.
> **Research Use Only:** RadiLens V2 is a research-stage decision-support engine. Outputs are uncalibrated research scores and post-hoc attributions, never clinical diagnoses.

---

## 1. Local Startup & Authentication

### Server Startup
Bind strictly to `127.0.0.1`:

```bash
source .venv/bin/activate
export RADILENS_OPERATOR_TOKEN="dev-local-operator-token"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### Local Operator Access
All upload, operator review, analysis, and artifact endpoints require the server-configured token via either header:
- `Authorization: Bearer <RADILENS_OPERATOR_TOKEN>`
- `X-RadiLens-Operator-Token: <RADILENS_OPERATOR_TOKEN>`

If `RADILENS_OPERATOR_TOKEN` is unset on the server, protected routes fail closed with `503 Service Unavailable`. Never embed this credential in frontend bundles.

### Trusted Operator Review Workflow
Uploaded images enter `review_status: "pending_review"` and **cannot** proceed to diagnostic inference until approved by a trusted local operator bound to the exact SHA-256 digest:

```bash
python -m backend.api.review_cli --upload-id upl_xxxxxxxxxxxx --approve --note "Verified frontal CXR"
```

---

## 2. Endpoints (`/api/v1`)

### System & Model Metadata (Read-Only)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service readiness, device (`cpu`), worker liveness, and queue depth. |
| `GET` | `/api/v1/models` | Supported classifiers from `ModelRegistry` (weights are **not** loaded at startup). |
| `GET` | `/api/v1/models/{model_id}` | Metadata for a single classifier (`404` if unknown). |
| `GET` | `/api/v1/capabilities` | Supported modes (`quick`, `detailed`, `comparative`), XAI methods (`gradcam`, `gradcam_plus`, `lime`, `shap`), and `EngineConfig` limits. |

### Uploads & Protected Image Retrieval
- **`POST /api/v1/uploads`** (`multipart/form-data`, field `file`):
  - Enforces `max_image_bytes` (default 25 MiB) while streaming bytes (ignores client `Content-Length`).
  - Validates JPEG/PNG headers, `<= 8192×8192` px, `<= 40 MP`, and decompression-bomb safety via `validate_and_load_image`.
  - Stores image privately under a server-generated filename and computes SHA-256.
  - Returns `201 Created` with `PublicUploadResponse` (`upload_id`, `detected_format`, `width`, `height`, `size_bytes`, `sha256`, `review_status`, `image_url`).
- **`GET /api/v1/uploads/{upload_id}`**: Returns `PublicUploadResponse`.
- **`GET /api/v1/uploads/{upload_id}/image`**: Protected image stream (`image/jpeg` or `image/png`).
- **`POST /api/v1/operator/uploads/{upload_id}/review`**:
  - Body: `{"decision": "approved" | "rejected", "expected_sha256": "<64-hex>", "note": "..."}`
  - Returns `409 Conflict` if `expected_sha256` does not match the stored file digest.

### Analyses & Job Lifecycle
- **`POST /api/v1/analyses`** (`202 Accepted`):
  - Body (`AnalysisSubmitRequest`, `extra="forbid"`):
    ```json
    {
      "upload_id": "upl_1234567890ab",
      "mode": "quick",
      "model_ids": ["densenet121"],
      "primary_model_id": "densenet121",
      "explanations": ["gradcam"],
      "run_segmentation": true,
      "use_lung_focused_input": false,
      "target_class_index": null,
      "save_artifacts": true,
      "compute_attribution_proxy": false,
      "attribution_proxy_threshold": 0.5
    }
    ```
  - Rejects `trusted_reviewed_input`, `is_synthetic_test_input`, and `preprocessing_override` (`422`).
  - Rejects unapproved/rejected uploads (`403`), budget violations (`422`), and full queues (`429`).
- **`GET /api/v1/analyses/{analysis_id}`**:
  - Returns `AnalysisJobResponse`:
    - `job_status`: `"queued" | "running" | "completed" | "partial_success" | "failed"`
    - `submitted_at`, `started_at`, `completed_at`, `error`
    - `result`: Full `backend.schemas.AnalysisResponse` once execution finishes (or `null` while queued/running).

### Protected Artifacts
- **`GET /api/v1/analyses/{analysis_id}/artifacts`**:
  - Returns `ArtifactManifestResponse` listing server-generated `artifact_id`, `kind`, `label`, `model_id`, `technique`, `target_class`, `media_type`, and protected `url`.
  - Artifact kinds: `normalized_image`, `segmentation_combined_mask`, `segmentation_left_mask`, `segmentation_right_mask`, `segmentation_lung_focused`, `segmentation_overlay`, `xai_heatmap`, `xai_overlay`, `xai_positive_overlay`, `xai_negative_overlay`.
- **`GET /api/v1/analyses/{analysis_id}/artifacts/{artifact_id}`**:
  - Streams PNG after verifying job ownership, directory containment (`outputs_dir`), and file existence (`404` if missing or outside containment).

---

## 3. Error Format & Status Codes

All HTTP, validation, and internal errors return a sanitized JSON payload (filesystem paths stripped):

```json
{
  "error": "HTTP Error | Validation Error | Internal Server Error",
  "detail": "Sanitized human-readable message",
  "code": "http_403 | validation_error | internal_error"
}
```

| Status | Meaning |
|---|---|
| `401` | Missing or invalid operator credential |
| `403` | Upload is `pending_review` or `rejected` |
| `404` | Unknown model, upload, analysis job, or artifact (including path containment failures) |
| `409` | Operator review `expected_sha256` mismatch |
| `413` | Upload payload exceeds `max_image_bytes` |
| `422` | Invalid image content, forbidden extra fields (`trusted_reviewed_input`, etc.), or resource budget violation |
| `429` | Bounded local inference queue is full |
| `503` | Server operator credential not configured |

---

## 4. Phase 5 Frontend Integration Notes

The current React frontend (`frontend-next/`) uses simulated demo metadata and synthetic SVG visualizations:
1. **Separate Demo Fields**: `demo_label`, `patient_id`, and `image_preview_url` in `frontend-next/src/types/radiology.ts` are frontend-only metadata and are **not** returned by `/api/v1/analyses/{analysis_id}` (`AnalysisResponse`).
2. **Real Artifact Rendering**: Replace synthetic SVG overlays in `XaiViewport.tsx` and `LungSegmentationPage.tsx` with authenticated `fetch(..., { headers })` / blob URLs pointing to `GET /api/v1/analyses/{analysis_id}/artifacts/{artifact_id}` (`normalized_image`, `xai_heatmap`, `xai_overlay`, `xai_positive_overlay`, `xai_negative_overlay`, `segmentation_overlay`, `segmentation_combined_mask`).
3. **Job Polling & Review Gate**: Poll `GET /api/v1/analyses/{analysis_id}` until `job_status` leaves `queued`/`running`, and handle `403` unreviewed-upload states cleanly.
4. **Model Thresholds & Versions**: Read `default_threshold` and `model_version` dynamically from `GET /api/v1/models` rather than static `0.50` / `v2.1.0-demo` placeholders.
