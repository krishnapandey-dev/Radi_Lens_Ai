import { API_BASE_URL, supabase } from '../lib/supabaseClient';
import type {
  AnalysisJobResponse,
  AnalysisSubmitRequest,
  AnalyticsResponse,
  ArtifactManifestResponse,
  BackendPatientRecord,
  BackendReportRecord,
  BackendSettingsState,
  BackendSettingsUpdateRequest,
  CapabilitiesResponse,
  DashboardResponse,
  HealthResponse,
  ModelMetadataItem,
  NotificationListResponse,
  OperatorReviewRequest,
  PaginatedActivityResponse,
  PaginatedAnalysesResponse,
  PaginatedPatientsResponse,
  PaginatedReportsResponse,
  PatientCreateRequest,
  PatientUpdateRequest,
  PublicUploadResponse,
  StorageUsageResponse,
} from '../types/radiology';

export class ApiError extends Error {
  status: number;
  code: string;
  detail: string;
  isSessionExpired: boolean;

  constructor(params: { status: number; code: string; detail: string; isSessionExpired?: boolean }) {
    super(params.detail);
    this.name = 'ApiError';
    this.status = params.status;
    this.code = params.code;
    this.detail = params.detail;
    this.isSessionExpired = Boolean(params.isSessionExpired);
  }
}

type SessionExpiredListener = () => void;
let sessionExpiredListener: SessionExpiredListener | null = null;

export function registerSessionExpiredListener(listener: SessionExpiredListener | null): void {
  sessionExpiredListener = listener;
}

function resolveTrustedApiUrl(path: string): string {
  const baseOrigin = new URL(API_BASE_URL).origin;
  if (/^https?:\/\//i.test(path)) {
    const parsed = new URL(path);
    if (parsed.origin !== baseOrigin) {
      throw new ApiError({
        status: 400,
        code: 'untrusted_origin',
        detail: `Refused authenticated request to untrusted origin (${parsed.origin}).`,
      });
    }
    return parsed.toString();
  }
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE_URL}${cleanPath}`;
}

async function resolveAccessToken(explicitToken?: string): Promise<string | null> {
  if (explicitToken) return explicitToken;
  if (!supabase) return null;
  const { data } = await supabase.auth.getSession();
  return data.session?.access_token ?? null;
}

function formatUserFacingError(code: string, rawDetail: string, status: number): string {
  if (code === 'validation_error' || /^body\./i.test(rawDetail)) {
    if (rawDetail.includes('body.mode')) {
      return 'The selected analysis type is unavailable on the server. Please refresh and try again.';
    }
    return 'Some submitted information is invalid. Please check your entries and try again.';
  }
  if (status === 401) {
    return 'Your session has expired. Please sign in again.';
  }
  if (status === 413) {
    return 'Storage limit reached or file is too large for this workspace.';
  }
  if (status === 429) {
    return 'The analysis service is currently busy with other requests. Please wait a moment and try again.';
  }
  return rawDetail;
}

async function parseErrorResponse(resp: Response): Promise<ApiError> {
  let code = `http_${resp.status}`;
  let detail = `Request failed with HTTP ${resp.status}.`;
  try {
    const body = (await resp.json()) as { code?: string; detail?: string; error?: string };
    if (body?.code) code = body.code;
    if (body?.detail) detail = body.detail;
    else if (body?.error) detail = body.error;
  } catch {
    // Keep generic HTTP error message if body is not JSON
  }
  const friendlyDetail = formatUserFacingError(code, detail, resp.status);
  const isSessionExpired = resp.status === 401;
  if (isSessionExpired && sessionExpiredListener) {
    sessionExpiredListener();
  }
  return new ApiError({ status: resp.status, code, detail: friendlyDetail, isSessionExpired });
}

export async function apiJson<T>(
  path: string,
  options: {
    method?: 'GET' | 'POST' | 'PATCH' | 'DELETE';
    body?: unknown;
    signal?: AbortSignal;
    token?: string;
    requireAuth?: boolean;
  } = {},
): Promise<T> {
  const { method = 'GET', body, signal, token, requireAuth = true } = options;
  const accessToken = await resolveAccessToken(token);
  if (requireAuth && !accessToken) {
    throw new ApiError({
      status: 401,
      code: 'missing_session',
      detail: 'Authentication session is missing or expired. Please sign in again.',
      isSessionExpired: true,
    });
  }

  const headers: Record<string, string> = {};
  if (accessToken) {
    headers.Authorization = `Bearer ${accessToken}`;
  }
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  const url = resolveTrustedApiUrl(path);
  const resp = await fetch(url, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });

  if (!resp.ok) {
    throw await parseErrorResponse(resp);
  }
  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

export async function apiUpload<T>(
  path: string,
  formData: FormData,
  options: { signal?: AbortSignal; token?: string } = {},
): Promise<T> {
  const accessToken = await resolveAccessToken(options.token);
  if (!accessToken) {
    throw new ApiError({
      status: 401,
      code: 'missing_session',
      detail: 'Authentication session is missing or expired. Please sign in again.',
      isSessionExpired: true,
    });
  }

  const url = resolveTrustedApiUrl(path);
  const resp = await fetch(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${accessToken}`,
    },
    body: formData,
    signal: options.signal,
  });

  if (!resp.ok) {
    throw await parseErrorResponse(resp);
  }
  return (await resp.json()) as T;
}

export async function apiBlob(
  path: string,
  options: { signal?: AbortSignal; token?: string } = {},
): Promise<{ blob: Blob; contentType: string }> {
  const accessToken = await resolveAccessToken(options.token);
  if (!accessToken) {
    throw new ApiError({
      status: 401,
      code: 'missing_session',
      detail: 'Authentication session is missing or expired. Please sign in again.',
      isSessionExpired: true,
    });
  }

  const url = resolveTrustedApiUrl(path);
  const resp = await fetch(url, {
    method: 'GET',
    headers: {
      Authorization: `Bearer ${accessToken}`,
    },
    signal: options.signal,
  });

  if (!resp.ok) {
    throw await parseErrorResponse(resp);
  }
  const blob = await resp.blob();
  return {
    blob,
    contentType: resp.headers.get('content-type') || blob.type || 'application/octet-stream',
  };
}

export async function fetchAuthenticatedObjectUrl(
  path: string,
  options: { signal?: AbortSignal; token?: string } = {},
): Promise<{ objectUrl: string; contentType: string; revoke: () => void }> {
  const { blob, contentType } = await apiBlob(path, options);
  const objectUrl = URL.createObjectURL(blob);
  return {
    objectUrl,
    contentType,
    revoke: () => URL.revokeObjectURL(objectUrl),
  };
}

// ---------------------------------------------------------------------------
// Endpoint Helpers (Phase 5.1 Core AI Workflow)
// ---------------------------------------------------------------------------

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiJson<HealthResponse>('/api/v1/health', { requireAuth: false, signal });
}

export function fetchCapabilities(signal?: AbortSignal): Promise<CapabilitiesResponse> {
  return apiJson<CapabilitiesResponse>('/api/v1/capabilities', { requireAuth: false, signal });
}

export function fetchModels(signal?: AbortSignal): Promise<ModelMetadataItem[]> {
  return apiJson<ModelMetadataItem[]>('/api/v1/models', { requireAuth: false, signal });
}

export function uploadRadiograph(file: File, signal?: AbortSignal): Promise<PublicUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  return apiUpload<PublicUploadResponse>('/api/v1/uploads', form, { signal });
}

export function fetchUpload(uploadId: string, signal?: AbortSignal): Promise<PublicUploadResponse> {
  return apiJson<PublicUploadResponse>(`/api/v1/uploads/${encodeURIComponent(uploadId)}`, { signal });
}

export function deleteUpload(uploadId: string): Promise<void> {
  return apiJson<void>(`/api/v1/uploads/${encodeURIComponent(uploadId)}`, { method: 'DELETE' });
}

export function fetchPendingReviewUploads(limit = 25, signal?: AbortSignal): Promise<PublicUploadResponse[]> {
  return apiJson<PublicUploadResponse[]>(`/api/v1/operator/uploads/pending?limit=${limit}`, { signal });
}

export function submitUploadReview(
  uploadId: string,
  payload: OperatorReviewRequest,
): Promise<PublicUploadResponse> {
  return apiJson<PublicUploadResponse>(
    `/api/v1/operator/uploads/${encodeURIComponent(uploadId)}/review`,
    { method: 'POST', body: payload },
  );
}

export function listBackendPatients(params: {
  limit?: number;
  offset?: number;
  search?: string;
  status?: 'Active' | 'Archived' | 'All';
  sortBy?: 'updated_at' | 'analysis_count' | 'patient_id';
  sortOrder?: 'asc' | 'desc';
  signal?: AbortSignal;
} = {}): Promise<PaginatedPatientsResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 100));
  qs.set('offset', String(params.offset ?? 0));
  if (params.search?.trim()) qs.set('q', params.search.trim());
  if (params.status) qs.set('status', params.status);
  if (params.sortBy) qs.set('sort_by', params.sortBy);
  if (params.sortOrder) qs.set('sort_order', params.sortOrder);
  return apiJson<PaginatedPatientsResponse>(`/api/v1/patients?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function createBackendPatient(payload: PatientCreateRequest): Promise<BackendPatientRecord> {
  return apiJson<BackendPatientRecord>('/api/v1/patients', { method: 'POST', body: payload });
}

export function getBackendPatient(
  patientId: string,
  signal?: AbortSignal,
): Promise<BackendPatientRecord> {
  return apiJson<BackendPatientRecord>(`/api/v1/patients/${encodeURIComponent(patientId)}`, {
    signal,
  });
}

export function updateBackendPatient(
  patientId: string,
  patch: PatientUpdateRequest,
): Promise<BackendPatientRecord> {
  return apiJson<BackendPatientRecord>(`/api/v1/patients/${encodeURIComponent(patientId)}`, {
    method: 'PATCH',
    body: patch,
  });
}

export function deleteBackendPatient(patientId: string): Promise<void> {
  return apiJson<void>(`/api/v1/patients/${encodeURIComponent(patientId)}`, {
    method: 'DELETE',
  });
}

export function listPatientAnalyses(
  patientId: string,
  params: { limit?: number; offset?: number; signal?: AbortSignal } = {},
): Promise<PaginatedAnalysesResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 50));
  qs.set('offset', String(params.offset ?? 0));
  return apiJson<PaginatedAnalysesResponse>(
    `/api/v1/patients/${encodeURIComponent(patientId)}/analyses?${qs.toString()}`,
    { signal: params.signal },
  );
}

export function submitAnalysis(payload: AnalysisSubmitRequest): Promise<AnalysisJobResponse> {
  return apiJson<AnalysisJobResponse>('/api/v1/analyses', { method: 'POST', body: payload });
}

export function fetchAnalysisJob(
  analysisId: string,
  signal?: AbortSignal,
): Promise<AnalysisJobResponse> {
  return apiJson<AnalysisJobResponse>(`/api/v1/analyses/${encodeURIComponent(analysisId)}`, {
    signal,
  });
}

export function listBackendAnalyses(params: {
  q?: string;
  mode?: string;
  modelId?: string;
  xaiTechnique?: string;
  predictedClass?: string;
  linkage?: 'linked' | 'standalone';
  jobStatus?: string;
  dateFrom?: string;
  dateTo?: string;
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
} = {}): Promise<PaginatedAnalysesResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 20));
  qs.set('offset', String(params.offset ?? 0));
  if (params.q?.trim()) qs.set('q', params.q.trim());
  if (params.mode) qs.set('mode', params.mode);
  if (params.modelId) qs.set('model_id', params.modelId);
  if (params.xaiTechnique) qs.set('xai_technique', params.xaiTechnique);
  if (params.predictedClass) qs.set('predicted_class', params.predictedClass);
  if (params.linkage) qs.set('linkage', params.linkage);
  if (params.jobStatus) qs.set('job_status', params.jobStatus);
  if (params.dateFrom) qs.set('date_from', params.dateFrom);
  if (params.dateTo) qs.set('date_to', params.dateTo);
  return apiJson<PaginatedAnalysesResponse>(`/api/v1/analyses?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function fetchArtifactManifest(
  analysisId: string,
  signal?: AbortSignal,
): Promise<ArtifactManifestResponse> {
  return apiJson<ArtifactManifestResponse>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}/artifacts`,
    { signal },
  );
}

// ---------------------------------------------------------------------------
// Endpoint Helpers (Phase 5.2 SaaS Workspace)
// ---------------------------------------------------------------------------

export function fetchDashboard(signal?: AbortSignal): Promise<DashboardResponse> {
  return apiJson<DashboardResponse>('/api/v1/dashboard', { signal });
}

export function fetchAnalytics(signal?: AbortSignal): Promise<AnalyticsResponse> {
  return apiJson<AnalyticsResponse>('/api/v1/analytics', { signal });
}

export function listBackendReports(params: {
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
} = {}): Promise<PaginatedReportsResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 50));
  qs.set('offset', String(params.offset ?? 0));
  return apiJson<PaginatedReportsResponse>(`/api/v1/reports?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function generateBackendReport(payload: {
  analysis_id: string;
  force_regenerate?: boolean;
}): Promise<BackendReportRecord> {
  return apiJson<BackendReportRecord>('/api/v1/reports', { method: 'POST', body: payload });
}

export function getBackendReport(
  reportId: string,
  signal?: AbortSignal,
): Promise<BackendReportRecord> {
  return apiJson<BackendReportRecord>(`/api/v1/reports/${encodeURIComponent(reportId)}`, {
    signal,
  });
}

export function retryBackendReport(reportId: string): Promise<BackendReportRecord> {
  return apiJson<BackendReportRecord>(
    `/api/v1/reports/${encodeURIComponent(reportId)}/retry`,
    { method: 'POST' },
  );
}

export function deleteBackendReport(reportId: string): Promise<void> {
  return apiJson<void>(`/api/v1/reports/${encodeURIComponent(reportId)}`, { method: 'DELETE' });
}

export function listBackendNotifications(params: {
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
} = {}): Promise<NotificationListResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 50));
  qs.set('offset', String(params.offset ?? 0));
  return apiJson<NotificationListResponse>(`/api/v1/notifications?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function markBackendNotificationRead(notificationId: string, read = true) {
  return apiJson(`/api/v1/notifications/${encodeURIComponent(notificationId)}`, {
    method: 'PATCH',
    body: { read },
  });
}

export function markAllBackendNotificationsRead(): Promise<{ updated: number }> {
  return apiJson<{ updated: number }>('/api/v1/notifications/read-all', { method: 'POST' });
}

export function listBackendActivity(params: {
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
} = {}): Promise<PaginatedActivityResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 20));
  qs.set('offset', String(params.offset ?? 0));
  return apiJson<PaginatedActivityResponse>(`/api/v1/activity?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function fetchBackendSettings(signal?: AbortSignal): Promise<BackendSettingsState> {
  return apiJson<BackendSettingsState>('/api/v1/settings', { signal });
}

export function updateBackendSettings(
  patch: BackendSettingsUpdateRequest,
): Promise<BackendSettingsState> {
  return apiJson<BackendSettingsState>('/api/v1/settings', { method: 'PATCH', body: patch });
}

export function fetchStorageUsage(signal?: AbortSignal): Promise<StorageUsageResponse> {
  return apiJson<StorageUsageResponse>('/api/v1/storage/usage', { signal });
}

export function downloadExportZip(signal?: AbortSignal): Promise<{ blob: Blob; contentType: string }> {
  return apiBlob('/api/v1/export', { signal });
}
