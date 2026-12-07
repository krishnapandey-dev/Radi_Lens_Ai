# RadiLens V2 — Full Backend API Contract (`/api/v1`)

> **Scope:** Phase 3.1 + Phase 3.2 FastAPI REST backend exposing `backend.ml.pipeline.RadiLensPipeline` and SaaS workspace services.
> **Persistence Notice (Development-Only):** Patient, job, report, notification, activity, and settings metadata are stored in an in-memory thread-safe repository (`InMemoryStateStore`) and **do not survive server restarts**. Uploaded images, artifacts, and PDFs are stored privately on the local filesystem. Persistent PostgreSQL/Supabase records and real multi-user RLS belong to Phase 4.
> **Research Use Only:** Model probabilities are uncalibrated raw scores, XAI heatmaps are post-hoc attributions, and experimental coverage proxies are not validated RALE or clinical severity scores.

---

## 1. Startup, Auth & Reviewer Authorization Boundary

```bash
source .venv/bin/activate
export RADILENS_OPERATOR_TOKEN="dev-local-operator-token"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

- OpenAPI docs: `http://127.0.0.1:8000/docs`
- CORS: Restricted to configured localhost origins (`http://127.0.0.1:5173`, `http://localhost:5173`, `http://127.0.0.1:4173`, `http://localhost:4173`) supporting `GET, POST, PATCH, DELETE, OPTIONS`.
- **Credential Enforcement**: All endpoints except `/api/v1/health`, `/api/v1/models`, `/api/v1/models/{model_id}`, and `/api/v1/capabilities` require `Authorization: Bearer <RADILENS_OPERATOR_TOKEN>` or `X-RadiLens-Operator-Token: <token>`. Missing/unset server tokens fail closed with `503`. Never expose this token in frontend bundles.
- **Reviewer Separation**: Frontend checkbox acknowledgment in the UI does **not** authorize inference. Only a trusted operator review call (`python -m backend.api.review_cli --upload-id <id> --approve`) bound to the exact uploaded SHA-256 digest permits `POST /api/v1/analyses`. Worker execution verifies SHA-256 directly on the exact bytes passed to `RadiLensPipeline.analyze`. Separate user/reviewer identity and RBAC will be implemented in Phase 4.

---

## 2. Implemented Endpoints (`/api/v1`)

### System & Capabilities
- `GET /health` -> `HealthResponse` (`status`, `device`, `queue_depth`, `max_queue_depth`, `worker_alive`, `models_registered`, `persistence_mode`)
- `GET /models`, `GET /models/{model_id}` -> `ModelMetadataItem` (from `ModelRegistry`; no weights loaded at startup)
- `GET /capabilities` -> `CapabilitiesResponse` (modes, models, XAI techniques, `EngineConfig` limits)

### Uploads & Operator Review
- `POST /uploads` (`201 Created`, multipart `file`) -> streams up to `max_image_bytes` (25 MiB default), validates JPEG/PNG + pixels/dimensions via `validate_and_load_image`, computes SHA-256, saves privately with `review_status="pending_review"`.
- `GET /uploads/{upload_id}` -> `PublicUploadResponse`
- `GET /uploads/{upload_id}/image` -> protected `image/png` or `image/jpeg` stream
- `POST /operator/uploads/{upload_id}/review` -> `OperatorReviewRequest` (`decision`, `expected_sha256`, `note`); returns `409` on digest mismatch.

### Patient Management (Pseudonymous Cohorts)
- `GET /patients` -> paginated `PaginatedPatientsResponse` (`items`, `total`, `limit`, `offset`). Query params: `q`, `status` (`Active|Archived|All`), `sort_by` (`updated_at|analysis_count|patient_id`), `sort_order` (`asc|desc`), `limit`, `offset`. `analysis_count` is computed dynamically from stored jobs.
- `POST /patients` (`201`) -> `PatientCreateRequest` (`patient_id` matching `^[A-Z]{2,4}-\d{3,6}$`, `age_band`, `sex`, `cohort`, `notes`, `status`). Returns `409` on duplicate ID.
- `GET /patients/{patient_id}` -> `PatientRecord` (`404` if missing)
- `PATCH /patients/{patient_id}` -> `PatientUpdateRequest` (supports edit, `Archived`, and `Active` restore)
- `DELETE /patients/{patient_id}` (`204`) -> returns `409 Conflict` if any stored analysis links to `patient_id` (safe deletion rule).
- `GET /patients/{patient_id}/analyses` -> paginated `PaginatedAnalysesResponse` linked to `patient_id`.

### Analyses, History & Artifacts
- `GET /analyses` -> paginated `PaginatedAnalysesResponse`. Query params: `q`, `mode`, `model_id`, `xai_technique`, `predicted_class` (`PNEUMONIA|NORMAL|BLOCKED`), `linkage` (`linked|standalone`), `job_status`, `date_from`, `date_to`, `limit`, `offset`.
- `POST /analyses` (`202 Accepted`) -> `AnalysisSubmitRequest` (`extra="forbid"` rejects `trusted_reviewed_input`, `is_synthetic_test_input`, `preprocessing_override`). Validates upload approval (`403`), optional `patient_id` existence (`404`) and `Active` status (`409`), request budget (`422`), and queue capacity (`429`; rejected submissions do **not** create orphaned history records). Preserves `request_config` on `AnalysisJobResponse`.
- `GET /analyses/{analysis_id}` -> `AnalysisJobResponse` (`job_status`: `queued | running | completed | partial_success | failed`). Completed `result` (`AnalysisResponse`) strips all server filesystem paths and internal `artifact_uri` strings while preserving scientific metadata.
- `GET /analyses/{analysis_id}/artifacts` -> `ArtifactManifestResponse`
- `GET /analyses/{analysis_id}/artifacts/{artifact_id}` -> protected `image/png` retrieval verified for strict `outputs_dir` containment and file existence.

### PDF Reports (ReportLab A4)
- `GET /reports` -> paginated `PaginatedReportsResponse` (`limit`, `offset`)
- `POST /reports` (`201`) -> `ReportCreateRequest` (`analysis_id`, optional `force_regenerate`). Reuses an existing `"ready"` PDF if present unless `force_regenerate=true`. Returns `409` if job is still `queued` or `running`.
- `GET /reports/{report_id}` -> `ReportRecord`
- `GET /reports/{report_id}/pdf` -> protected `application/pdf` stream (contained in `reports_dir`)
- `POST /reports/{report_id}/retry` -> regenerates PDF cleanly and updates timestamp/status
- `DELETE /reports/{report_id}` (`204`) -> removes report record and deletes its private PDF file.

### Dashboard, Analytics, Notifications, Settings & Data Management
- `GET /dashboard` -> `DashboardResponse` computed strictly from stored patients, analyses, and ready reports (`empty=true` when no records exist).
- `GET /analytics` -> `AnalyticsResponse` (`date_from`, `date_to`, `model_id` filters). Returns `median_latency_ms`, `agreement_rate_pct`, `xai_success_rate_pct`, `model_usage`, `xai_usage`, `prediction_distribution`, `activity_series`, and `evaluation_metrics_available=false` (never fabricates accuracy/ROC-AUC).
- `GET /notifications` -> `NotificationListResponse` (`items`, `total`, `unread_count`, `limit`, `offset`)
- `PATCH /notifications/{notification_id}` -> `{"read": true | false}`
- `POST /notifications/read-all` -> marks all unread notifications read (`{"marked_read": N}`)
- `GET /settings` and `PATCH /settings` -> `SettingsState` / `SettingsUpdateRequest`; validates Studio default combinations (e.g., `default_mode="quick"` with non-`gradcam` `default_xai` is rejected with `422`).
- `GET /activity` -> paginated `PaginatedActivityResponse` of real server operations.
- `GET /storage/usage` -> `StorageUsageResponse` (actual file counts & byte sizes in private upload, artifact, and report directories + `persistence_mode`).
- `GET /export` -> protected `application/zip` archive (`research_records.json` + verified artifacts and ready PDFs; excludes credentials and model weights).

---

## 3. Frontend Screen Group -> Backend API Mapping

| Frontend Screen Group | Required Phase 3.2 Endpoints |
|---|---|
| Dashboard (`/dashboard`) | `GET /dashboard`, `GET /health` |
| Studio Upload & Configure (`/studio/upload`, `/studio/configure`) | `GET /capabilities`, `GET /models`, `GET /patients`, `POST /uploads`, `GET /uploads/{id}`, `GET /uploads/{id}/image`, `GET /settings` |
| Studio Review & Execution (`/studio/review`) | `POST /analyses`, `GET /analyses/{id}` (poll until terminal status) |
| Results, Segmentation, Comparison, Severity (`/results/:id*`) | `GET /analyses/{id}`, `GET /analyses/{id}/artifacts`, `GET /analyses/{id}/artifacts/{artifact_id}` |
| Patient Registry, Profile & Form (`/patients*`) | `GET /patients`, `POST /patients`, `GET /patients/{id}`, `PATCH /patients/{id}`, `DELETE /patients/{id}`, `GET /patients/{id}/analyses` |
| Analysis History (`/history`) | `GET /analyses` (with filters + `request_config` for Repeat in Studio) |
| Report Center & PDF Preview (`/reports*`) | `GET /reports`, `POST /reports`, `GET /reports/{id}`, `GET /reports/{id}/pdf`, `POST /reports/{id}/retry`, `DELETE /reports/{id}` |
| Analytics (`/analytics`) | `GET /analytics` |
| Model Library (`/models`) | `GET /models`, `GET /models/{model_id}`, `GET /capabilities` |
| Notifications (`/notifications` & `AppShell` badge) | `GET /notifications`, `PATCH /notifications/{id}`, `POST /notifications/read-all` |
| Settings (`/settings`) | `GET /settings`, `PATCH /settings`, `GET /activity`, `GET /storage/usage`, `GET /export` |

---

## 4. Phase 5 Frontend Integration Requirements

1. **Remove Mock Service & Static Fallbacks**: Replace `frontend-next/src/mocks/mockData.ts` / `buildSimulatedAnalysisResponse` calls in `analysisService.ts` with typed `fetch` / React Query clients calling `/api/v1/*`.
2. **Separate Demo-Only Type Fields**: Keep UI-only fields (`demo_label`, `image_preview_url`, `AnalysisResponse.patient_id` synthetic fallback) separate from the canonical backend `AnalysisJobResponse` (`analysis_id`, `patient_id`, `job_status`, `request_config`, `result`).
3. **Authenticated Media & Artifact Rendering**: Replace synthetic SVG overlays in `XaiViewport.tsx` and `LungSegmentationPage.tsx` with authenticated blob URLs fetched from `/api/v1/uploads/{upload_id}/image` and `/api/v1/analyses/{analysis_id}/artifacts/{artifact_id}`. Revoke object URLs on unmount and avoid `localStorage` persistence of medical images.
4. **Job Polling & Review State**: After `POST /analyses` returns `202`, poll `GET /analyses/{analysis_id}` while `job_status` is `queued` or `running`. Surface `pending_review` / `403` cleanly so the researcher runs operator review prior to inference without weakening the checkbox disclaimer.
5. **Report Downloads & Persistent Settings**: Trigger real downloads/previews from `GET /reports/{report_id}/pdf` and load/save Studio defaults via `GET /settings` and `PATCH /settings`.
