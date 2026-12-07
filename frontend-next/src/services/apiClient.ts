import { API_BASE_URL, supabase } from '../lib/supabaseClient';
import type {
  AnalysisJobResponse,
  AnalysisSubmitRequest,
  ArtifactManifestResponse,
  BackendPatientRecord,
  CapabilitiesResponse,
  HealthResponse,
  ModelMetadataItem,
  OperatorReviewRequest,
  PaginatedAnalysesResponse,
  PaginatedPatientsResponse,
  PatientCreateRequest,
  PublicUploadResponse,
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

async function resolveAccessToken(explicitToken?: string): Promise<string | null> {
  if (explicitToken) return explicitToken;
  if (!supabase) return null;
  const { data } = await supabase.auth.getSession();
  return data.session?.access_token ?? null;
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
  const isSessionExpired = resp.status === 401;
  if (isSessionExpired && sessionExpiredListener) {
    sessionExpiredListener();
  }
  return new ApiError({ status: resp.status, code, detail, isSessionExpired });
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

  const url = path.startsWith('http') ? path : `${API_BASE_URL}${path}`;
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

  const url = path.startsWith('http') ? path : `${API_BASE_URL}${path}`;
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

  const url = path.startsWith('http') ? path : `${API_BASE_URL}${path}`;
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
  signal?: AbortSignal;
} = {}): Promise<PaginatedPatientsResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 100));
  qs.set('offset', String(params.offset ?? 0));
  if (params.search?.trim()) qs.set('search', params.search.trim());
  return apiJson<PaginatedPatientsResponse>(`/api/v1/patients?${qs.toString()}`, {
    signal: params.signal,
  });
}

export function createBackendPatient(payload: PatientCreateRequest): Promise<BackendPatientRecord> {
  return apiJson<BackendPatientRecord>('/api/v1/patients', { method: 'POST', body: payload });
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
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
} = {}): Promise<PaginatedAnalysesResponse> {
  const qs = new URLSearchParams();
  qs.set('limit', String(params.limit ?? 20));
  qs.set('offset', String(params.offset ?? 0));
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
