import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowRight,
  Ban,
  CheckCircle2,
  Clock,
  FolderOpen,
  Loader2,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useAuth } from '../../context/AuthContext';
import { EMPTY_UPLOAD, useStudio } from '../../context/StudioContext';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';
import { validateImageMetadata } from '../../services/analysisService';
import {
  ApiError,
  createBackendPatient,
  deleteUpload,
  fetchPendingReviewUploads,
  fetchUpload,
  listBackendPatients,
  submitUploadReview,
  uploadRadiograph,
} from '../../services/apiClient';
import type { PublicUploadResponse } from '../../types/radiology';

function PendingReviewImagePreview({ uploadId }: { uploadId: string }) {
  const { objectUrl, loading, error } = useAuthenticatedImage(
    `/api/v1/operator/uploads/${encodeURIComponent(uploadId)}/image`,
  );
  if (loading) {
    return (
      <div className="w-full h-full flex items-center justify-center text-text-muted">
        <Loader2 className="w-5 h-5 animate-spin" aria-hidden="true" />
      </div>
    );
  }
  if (error || !objectUrl) {
    return (
      <div className="w-full h-full flex items-center justify-center text-xs text-error p-xs text-center">
        {error || 'Preview unavailable'}
      </div>
    );
  }
  return <img src={objectUrl} alt={`Pending upload ${uploadId}`} className="w-full h-full object-contain" />;
}

export function StudioUploadPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user, profile } = useAuth();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const {
    upload,
    setUpload,
    resetUpload,
    linkageMode,
    setLinkageMode,
    selectedPatientId,
    setSelectedPatientId,
    newPatientAlias,
    setNewPatientAlias,
    newPatientAgeBand,
    setNewPatientAgeBand,
  } = useStudio();

  const [patientSearch, setPatientSearch] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [reviewNote, setReviewNote] = useState('');
  const [selectedPendingId, setSelectedPendingId] = useState<string | null>(null);
  const [patientError, setPatientError] = useState<string | null>(null);

  const authPreview = useAuthenticatedImage(upload.imageUrl);

  const patientsQuery = useQuery({
    queryKey: ['patients', user?.id],
    queryFn: ({ signal }) => listBackendPatients({ limit: 100, offset: 0, signal }),
    enabled: Boolean(user?.id),
  });

  const pendingReviewQuery = useQuery({
    queryKey: ['operator-pending-uploads', user?.id],
    queryFn: ({ signal }) => fetchPendingReviewUploads(25, signal),
    enabled: Boolean(user?.id && profile?.is_reviewer),
  });

  // Sync review status if an existing upload is still pending_review
  useEffect(() => {
    if (!upload.uploadId || upload.reviewStatus !== 'pending_review') return;
    const timer = window.setInterval(async () => {
      try {
        const latest = await fetchUpload(upload.uploadId as string);
        setUpload((prev) =>
          prev.uploadId === latest.upload_id
            ? {
                ...prev,
                reviewStatus: latest.review_status,
                reviewedSha256: latest.reviewed_sha256,
                reviewerNote: latest.reviewer_note,
              }
            : prev,
        );
      } catch {
        // Ignore transient poll errors; user can refresh manually
      }
    }, 5000);
    return () => window.clearInterval(timer);
  }, [upload.uploadId, upload.reviewStatus, setUpload]);

  const uploadMutation = useMutation({
    mutationFn: (file: File) => uploadRadiograph(file),
    onSuccess: (res: PublicUploadResponse) => {
      setUpload({
        sourceType: 'file',
        uploadId: res.upload_id,
        fileName: res.original_filename,
        format: res.detected_format === 'JPEG' ? 'JPEG' : 'PNG',
        sizeBytes: res.size_bytes,
        width: res.width,
        height: res.height,
        previewUrl: null,
        imageUrl: res.image_url,
        validationError: null,
        sha256: res.sha256,
        sha256Preview: res.sha256,
        reviewStatus: res.review_status,
        reviewedSha256: res.reviewed_sha256,
        reviewerNote: res.reviewer_note,
        isUploading: false,
        uploadError: null,
        reviewerAcknowledged: res.review_status === 'approved',
      });
      if (profile?.is_reviewer) {
        void queryClient.invalidateQueries({ queryKey: ['operator-pending-uploads'] });
      }
    },
    onError: (err: unknown) => {
      const detail =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : 'Server upload failed.';
      setUpload((prev) => ({
        ...prev,
        sourceType: 'rejected_demo',
        uploadId: null,
        imageUrl: null,
        isUploading: false,
        validationError: detail,
        uploadError: detail,
        sha256: null,
        sha256Preview: 'rejected',
      }));
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (uploadId: string) => deleteUpload(uploadId),
    onSuccess: () => {
      resetUpload();
      if (profile?.is_reviewer) {
        void queryClient.invalidateQueries({ queryKey: ['operator-pending-uploads'] });
      }
    },
    onError: (err: unknown) => {
      const detail = err instanceof ApiError ? err.detail : 'Failed to delete upload.';
      setUpload((prev) => ({ ...prev, uploadError: detail }));
    },
  });

  const reviewMutation = useMutation({
    mutationFn: (params: {
      uploadId: string;
      decision: 'approved' | 'rejected';
      expectedSha256: string;
      note?: string;
    }) =>
      submitUploadReview(params.uploadId, {
        decision: params.decision,
        expected_sha256: params.expectedSha256,
        note: params.note || null,
      }),
    onSuccess: (updated) => {
      setReviewNote('');
      if (upload.uploadId === updated.upload_id) {
        setUpload((prev) => ({
          ...prev,
          reviewStatus: updated.review_status,
          reviewedSha256: updated.reviewed_sha256,
          reviewerNote: updated.reviewer_note,
          reviewerAcknowledged: updated.review_status === 'approved',
        }));
      }
      setSelectedPendingId(null);
      void queryClient.invalidateQueries({ queryKey: ['operator-pending-uploads'] });
    },
  });

  const createPatientMutation = useMutation({
    mutationFn: () =>
      createBackendPatient({
        patient_id: newPatientAlias.trim().toUpperCase(),
        age_band: newPatientAgeBand,
        sex: 'Unspecified',
        cohort: 'Studio-Linked',
      }),
    onSuccess: (created) => {
      setPatientError(null);
      setSelectedPatientId(created.patient_id);
      setLinkageMode('existing');
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
    },
    onError: (err: unknown) => {
      setPatientError(err instanceof ApiError ? err.detail : 'Failed to create patient record.');
    },
  });

  const backendPatients = patientsQuery.data?.items ?? [];
  const activePatients = backendPatients.filter((p) => p.status !== 'Archived');
  const filteredPatients = activePatients.filter((p) =>
    p.patient_id.toLowerCase().includes(patientSearch.trim().toLowerCase()),
  );
  const activePatient =
    backendPatients.find((p) => p.patient_id === selectedPatientId) ??
    activePatients[0] ??
    backendPatients[0];

  const handleFile = (file: File) => {
    const isJpegOrPng =
      file.type === 'image/jpeg' ||
      file.type === 'image/png' ||
      /\.(jpe?g|png)$/i.test(file.name);

    if (!isJpegOrPng) {
      setUpload({
        ...EMPTY_UPLOAD,
        sourceType: 'rejected_demo',
        fileName: file.name,
        format: 'UNSUPPORTED',
        sizeBytes: file.size,
        validationError: `Unsupported file (${file.name}). Only JPEG and PNG frontal chest radiographs (≤ 25 MiB, ≤ 40 MP) are permitted.`,
        sha256Preview: 'blocked',
      });
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const check = validateImageMetadata(file, img.naturalWidth, img.naturalHeight);
      URL.revokeObjectURL(objectUrl);
      if (!check.valid) {
        setUpload({
          ...EMPTY_UPLOAD,
          sourceType: 'rejected_demo',
          fileName: file.name,
          format: check.format ?? 'UNSUPPORTED',
          sizeBytes: file.size,
          width: img.naturalWidth,
          height: img.naturalHeight,
          validationError: check.error,
          sha256Preview: 'blocked',
        });
        return;
      }

      setUpload({
        ...EMPTY_UPLOAD,
        sourceType: 'file',
        fileName: file.name,
        format: check.format ?? 'PNG',
        sizeBytes: file.size,
        width: img.naturalWidth,
        height: img.naturalHeight,
        isUploading: true,
      });
      uploadMutation.mutate(file);
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setUpload({
        ...EMPTY_UPLOAD,
        sourceType: 'rejected_demo',
        fileName: file.name,
        format: 'UNSUPPORTED',
        sizeBytes: file.size,
        validationError: 'Unable to decode image bytes as a valid JPEG or PNG radiograph.',
        sha256Preview: 'blocked',
      });
    };
    img.src = objectUrl;
  };

  const handleRemove = () => {
    if (upload.uploadId) {
      deleteMutation.mutate(upload.uploadId);
    } else {
      resetUpload();
    }
  };

  const handleContinue = async () => {
    setPatientError(null);
    if (linkageMode === 'new') {
      try {
        const created = await createPatientMutation.mutateAsync();
        setSelectedPatientId(created.patient_id);
        setLinkageMode('existing');
      } catch {
        return;
      }
    }
    navigate('/studio/configure');
  };

  const hasValidUpload =
    Boolean(upload.uploadId) && upload.validationError === null && !upload.isUploading;
  const patientValid =
    linkageMode === 'standalone' ||
    (linkageMode === 'existing' &&
      Boolean(selectedPatientId) &&
      backendPatients.some((p) => p.patient_id === selectedPatientId)) ||
    (linkageMode === 'new' && /^[A-Z]{2,4}-\d{3,6}$/.test(newPatientAlias.trim().toUpperCase()));
  const canProceed = hasValidUpload && patientValid && !createPatientMutation.isPending;

  const pendingUploads = pendingReviewQuery.data ?? [];
  const activePending =
    pendingUploads.find((u) => u.upload_id === selectedPendingId) ?? pendingUploads[0] ?? null;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'AI Diagnostic Studio', to: '/studio/upload' },
        { label: 'New Analysis' },
      ]}
    >
      {/* Header & Stepper */}
      <div className="flex flex-col gap-md">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
          <div>
            <h1 className="font-headline text-headline-lg text-on-surface">AI Diagnostic Studio</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Step 1 of 4: Upload a frontal chest radiograph to private storage, assign patient scope, and inspect trusted review status.
            </p>
          </div>
          {upload.uploadId && (
            <StatusBadge
              tone={
                upload.reviewStatus === 'approved'
                  ? 'success'
                  : upload.reviewStatus === 'rejected'
                    ? 'error'
                    : 'warning'
              }
              label={
                upload.reviewStatus === 'approved'
                  ? 'Review Approved'
                  : upload.reviewStatus === 'rejected'
                    ? 'Review Rejected'
                    : 'Pending Review'
              }
              icon={
                upload.reviewStatus === 'approved'
                  ? CheckCircle2
                  : upload.reviewStatus === 'rejected'
                    ? Ban
                    : Clock
              }
            />
          )}
        </div>

        <StudioStepper currentStep={1} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg">
        {/* Left 7 cols: Image Upload & Preview */}
        <section className="lg:col-span-7 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between gap-sm">
              <h2 className="font-title text-title-lg text-on-surface">Frontal Chest Radiograph</h2>
              <span className="font-label text-label-md text-text-muted">JPEG or PNG only</span>
            </div>

            {/* Dropzone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) handleFile(dropped);
              }}
              className={`border-2 border-dashed rounded-md p-lg text-center flex flex-col items-center gap-xs transition-colors ${
                dragActive ? 'border-primary bg-primary-container/20' : 'border-outline-strong bg-surface'
              }`}
            >
              <div className="w-10 h-10 rounded-full bg-primary-container text-primary flex items-center justify-center">
                {upload.isUploading ? (
                  <Loader2 className="w-5 h-5 animate-spin" aria-hidden="true" />
                ) : (
                  <Upload className="w-5 h-5" aria-hidden="true" />
                )}
              </div>
              <p className="font-title text-title-md text-on-surface">
                {upload.isUploading
                  ? 'Uploading & validating radiograph...'
                  : 'Drag and drop a frontal chest X-ray here'}
              </p>
              <p className="font-body text-body-sm text-on-surface-variant">
                Max file size: <span className="tabular-nums font-medium">25 MiB</span> · Max dimensions:{' '}
                <span className="tabular-nums font-medium">8192×8192 px</span> · Max{' '}
                <span className="tabular-nums font-medium">40 MP</span>
              </p>
              <p className="font-body text-body-sm text-text-muted">
                DICOM, CT, MRI, and lateral chest X-rays are not supported.
              </p>
              <label className="mt-xs inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-surface-card border border-outline text-on-surface font-label text-label-lg hover:bg-surface-muted cursor-pointer">
                <FolderOpen className="w-[18px] h-[18px]" aria-hidden="true" />
                <span>Browse Files</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png"
                  disabled={upload.isUploading}
                  className="sr-only"
                  onChange={(e) => {
                    const selected = e.target.files?.[0];
                    if (selected) handleFile(selected);
                  }}
                />
              </label>
            </div>

            {upload.uploadError && upload.validationError !== upload.uploadError && (
              <div className="p-sm rounded-sm bg-error-container/40 border border-error/40 text-on-error-container text-body-sm flex items-center gap-xs">
                <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{upload.uploadError}</span>
              </div>
            )}

            {upload.validationError ? (
              <div
                className="border border-error/40 rounded-md p-md bg-error-container/40 flex flex-col gap-xs"
                role="alert"
              >
                <div className="flex items-center justify-between gap-xs">
                  <div className="flex items-center gap-xs text-on-error-container font-title text-title-md">
                    <Ban className="w-5 h-5" aria-hidden="true" />
                    <span>Input Rejected — Analysis Blocked</span>
                  </div>
                  <span className="font-label text-label-md text-on-error-container bg-error-container px-xs py-micro rounded-full">
                    Failed Screening
                  </span>
                </div>
                <p className="font-body text-body-sm text-on-error-container">{upload.validationError}</p>
              </div>
            ) : upload.uploadId ? (
              <div className="border border-outline rounded-md p-md bg-surface flex flex-col gap-md">
                <div className="flex flex-col sm:flex-row gap-md items-start">
                  <div className="w-28 h-28 rounded-sm bg-viewer-canvas overflow-hidden shrink-0 border border-outline flex items-center justify-center">
                    {authPreview.loading ? (
                      <Loader2 className="w-5 h-5 animate-spin text-text-muted" aria-hidden="true" />
                    ) : authPreview.objectUrl ? (
                      <img
                        src={authPreview.objectUrl}
                        alt={upload.fileName}
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <span className="text-xs text-text-muted px-xs text-center">
                        {authPreview.error || 'Private preview'}
                      </span>
                    )}
                  </div>
                  <div className="flex-1 min-w-0 flex flex-col gap-xs w-full">
                    <div className="flex flex-wrap items-center justify-between gap-xs">
                      <span className="font-mono text-mono-sm text-on-surface truncate">
                        {upload.fileName}
                      </span>
                      <StatusBadge tone="success" label={`ID: ${upload.uploadId}`} icon={CheckCircle2} />
                    </div>
                    <div className="grid grid-cols-3 gap-xs font-body text-body-sm text-on-surface-variant tabular-nums">
                      <div>
                        <span className="text-text-muted block">Size</span>
                        {(upload.sizeBytes / (1024 * 1024)).toFixed(2)} MiB
                      </div>
                      <div>
                        <span className="text-text-muted block">Dimensions</span>
                        {upload.width} × {upload.height} px
                      </div>
                      <div>
                        <span className="text-text-muted block">Format</span>
                        {upload.format}
                      </div>
                    </div>
                    <div className="flex items-center gap-md pt-micro">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-micro font-label text-label-md text-primary hover:underline"
                      >
                        <RefreshCw className="w-4 h-4" aria-hidden="true" />
                        Replace image
                      </button>
                      <button
                        type="button"
                        disabled={deleteMutation.isPending}
                        onClick={handleRemove}
                        className="inline-flex items-center gap-micro font-label text-label-md text-error hover:underline"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                        {deleteMutation.isPending ? 'Removing...' : 'Remove'}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="border border-outline rounded-md p-md bg-surface text-center text-body-sm text-text-muted">
                No radiograph uploaded yet. Select or drop a JPEG or PNG chest X-ray above.
              </div>
            )}
          </article>

          {/* Authorized Reviewer Queue (visible only to server-verified reviewers) */}
          {profile?.is_reviewer && (
            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
              <div className="flex items-center justify-between gap-sm">
                <div>
                  <h2 className="font-title text-title-lg text-on-surface">Trusted Reviewer Queue</h2>
                  <p className="font-body text-body-sm text-on-surface-variant">
                    Inspect pending uploaded images and bind approval or rejection to the exact SHA-256 digest.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void pendingReviewQuery.refetch()}
                  className="inline-flex items-center gap-micro px-sm py-micro rounded-sm border border-outline text-label-md hover:bg-surface-muted"
                >
                  <RefreshCw className="w-4 h-4" aria-hidden="true" />
                  Refresh
                </button>
              </div>

              {pendingReviewQuery.isLoading ? (
                <p className="text-body-sm text-text-muted">Loading pending uploads...</p>
              ) : pendingUploads.length === 0 ? (
                <p className="text-body-sm text-text-muted">No pending uploads require review.</p>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-12 gap-md">
                  <div className="md:col-span-5 flex flex-col gap-micro max-h-56 overflow-y-auto">
                    {pendingUploads.map((item) => {
                      const active = activePending?.upload_id === item.upload_id;
                      return (
                        <button
                          key={item.upload_id}
                          type="button"
                          onClick={() => setSelectedPendingId(item.upload_id)}
                          className={`text-left p-xs rounded-sm border text-body-sm ${
                            active
                              ? 'border-primary bg-primary-container/25'
                              : 'border-outline bg-surface hover:bg-surface-muted'
                          }`}
                        >
                          <div className="font-mono text-mono-sm text-on-surface truncate">
                            {item.upload_id}
                          </div>
                          <div className="text-xs text-text-muted truncate">
                            {item.original_filename} · {item.width}×{item.height}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                  {activePending && (
                    <div className="md:col-span-7 flex flex-col gap-sm border border-outline rounded-sm p-sm bg-surface">
                      <div className="h-36 rounded-sm bg-viewer-canvas border border-outline overflow-hidden">
                        <PendingReviewImagePreview uploadId={activePending.upload_id} />
                      </div>
                      <div className="text-xs font-mono break-all text-on-surface-variant">
                        SHA-256: {activePending.sha256}
                      </div>
                      <input
                        type="text"
                        value={reviewNote}
                        onChange={(e) => setReviewNote(e.target.value)}
                        placeholder="Optional reviewer note (e.g., Frontal PA verified)"
                        className="w-full min-h-9 px-sm py-micro rounded-sm bg-surface-card border border-outline text-body-sm"
                      />
                      {reviewMutation.isError && (
                        <p className="text-xs text-error">
                          {reviewMutation.error instanceof ApiError
                            ? reviewMutation.error.detail
                            : 'Review submission failed.'}
                        </p>
                      )}
                      <div className="flex items-center gap-xs">
                        <button
                          type="button"
                          disabled={reviewMutation.isPending}
                          onClick={() =>
                            reviewMutation.mutate({
                              uploadId: activePending.upload_id,
                              decision: 'approved',
                              expectedSha256: activePending.sha256,
                              note: reviewNote.trim() || undefined,
                            })
                          }
                          className="flex-1 min-h-9 px-sm rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover"
                        >
                          Approve Digest
                        </button>
                        <button
                          type="button"
                          disabled={reviewMutation.isPending}
                          onClick={() =>
                            reviewMutation.mutate({
                              uploadId: activePending.upload_id,
                              decision: 'rejected',
                              expectedSha256: activePending.sha256,
                              note: reviewNote.trim() || 'Rejected during visual screening',
                            })
                          }
                          className="flex-1 min-h-9 px-sm rounded-sm border border-error text-error font-label text-label-md hover:bg-error-container/30"
                        >
                          Reject
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </article>
          )}
        </section>

        {/* Right 5 cols: Patient Linkage & Screening */}
        <section className="lg:col-span-5 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div>
              <h2 className="font-title text-title-lg text-on-surface">Patient Record Linkage</h2>
              <p className="font-body text-body-sm text-on-surface-variant">
                Run a standalone study or link to a pseudonymous patient record in your workspace.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-xs" role="radiogroup" aria-label="Patient linkage mode">
              {[
                {
                  value: 'standalone' as const,
                  title: 'Standalone Research Analysis',
                  desc: 'No patient record created or linked',
                },
                {
                  value: 'existing' as const,
                  title: 'Link to Existing Patient',
                  desc: 'Associate with a pseudonymous registry ID',
                },
                {
                  value: 'new' as const,
                  title: 'Create New Patient Record',
                  desc: 'Register a new pseudonymous ID in PostgreSQL',
                },
              ].map((opt) => {
                const selected = linkageMode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setLinkageMode(opt.value)}
                    className={`text-left rounded-sm p-sm border transition-colors ${
                      selected
                        ? 'border-primary bg-primary-container/25'
                        : 'border-outline bg-surface hover:bg-surface-muted'
                    }`}
                  >
                    <div className="font-title text-title-md text-on-surface">{opt.title}</div>
                    <div className="font-body text-body-sm text-text-muted">{opt.desc}</div>
                  </button>
                );
              })}
            </div>

            {linkageMode === 'existing' && (
              <div className="flex flex-col gap-xs pt-xs border-t border-outline">
                <label className="relative block">
                  <Search className="w-4 h-4 text-text-muted absolute left-3 top-3" aria-hidden="true" />
                  <input
                    type="search"
                    value={patientSearch}
                    onChange={(e) => setPatientSearch(e.target.value)}
                    placeholder="Search patient ID (e.g., PT-0492)"
                    className="w-full min-h-10 pl-9 pr-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                  />
                </label>
                <div className="max-h-40 overflow-y-auto flex flex-col gap-micro">
                  {patientsQuery.isLoading ? (
                    <p className="text-body-sm text-text-muted py-xs">Loading patient records...</p>
                  ) : filteredPatients.length === 0 ? (
                    <p className="text-body-sm text-text-muted py-xs">
                      No active patient records found. Switch to standalone or create one below.
                    </p>
                  ) : (
                    filteredPatients.map((pt) => {
                      const active = activePatient?.patient_id === pt.patient_id;
                      return (
                        <button
                          key={pt.patient_id}
                          type="button"
                          onClick={() => setSelectedPatientId(pt.patient_id)}
                          className={`flex items-center justify-between px-sm py-xs rounded-sm border text-left ${
                            active
                              ? 'border-primary bg-primary-container/30'
                              : 'border-outline bg-surface hover:bg-surface-muted'
                          }`}
                        >
                          <div>
                            <span className="font-mono text-mono-sm text-on-surface font-medium">
                              {pt.patient_id}
                            </span>
                            <span className="block text-xs text-text-muted">
                              {pt.age_band} · {pt.cohort || 'General'}
                            </span>
                          </div>
                          <span className="text-xs text-text-muted tabular-nums">
                            {pt.analysis_count} runs
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}

            {linkageMode === 'new' && (
              <div className="flex flex-col gap-xs pt-xs border-t border-outline">
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Pseudonymous Patient ID</span>
                  <input
                    type="text"
                    value={newPatientAlias}
                    onChange={(e) => setNewPatientAlias(e.target.value)}
                    placeholder="PT-0501"
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline font-mono text-body-sm"
                  />
                </label>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Age Band</span>
                  <select
                    value={newPatientAgeBand}
                    onChange={(e) => setNewPatientAgeBand(e.target.value)}
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                  >
                    <option value="18–29">18–29</option>
                    <option value="30–39">30–39</option>
                    <option value="40–49">40–49</option>
                    <option value="50–59">50–59</option>
                    <option value="60+">60+</option>
                  </select>
                </label>
                {patientError && <p className="text-xs text-error">{patientError}</p>}
              </div>
            )}
          </article>

          {/* View Screening & Trusted Review */}
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between gap-xs">
              <h2 className="font-title text-title-lg text-on-surface">Server Validation &amp; Review</h2>
              <StatusBadge
                tone={
                  upload.validationError
                    ? 'error'
                    : upload.reviewStatus === 'approved'
                      ? 'success'
                      : 'warning'
                }
                label={
                  upload.validationError
                    ? 'Blocked'
                    : upload.reviewStatus === 'approved'
                      ? 'Approved'
                      : upload.reviewStatus === 'rejected'
                        ? 'Rejected'
                        : 'Pending'
                }
                icon={upload.validationError ? Ban : ShieldCheck}
              />
            </div>

            <div className="p-sm rounded-sm bg-surface border border-outline space-y-micro font-body text-body-sm">
              <div className="flex justify-between">
                <span className="text-text-muted">Upload ID</span>
                <span className="font-mono text-mono-sm text-on-surface">
                  {upload.uploadId ?? 'Not uploaded'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-text-muted">Server Dimensions</span>
                <span className="text-on-surface font-medium">
                  {upload.width > 0 ? `${upload.width}×${upload.height} px (${upload.format})` : 'N/A'}
                </span>
              </div>
              <div className="flex flex-col gap-micro">
                <span className="text-text-muted">SHA-256 Digest</span>
                <span className="font-mono text-xs break-all text-on-surface">
                  {upload.sha256 ?? 'Computed on server upload'}
                </span>
              </div>
              {upload.reviewerNote && (
                <div className="flex justify-between pt-micro border-t border-outline">
                  <span className="text-text-muted">Reviewer Note</span>
                  <span className="text-on-surface">{upload.reviewerNote}</span>
                </div>
              )}
            </div>

            {!profile?.is_reviewer ? (
              <div className="p-sm rounded-sm bg-primary-container/30 border border-primary/20 text-body-sm text-on-surface">
                Trusted reviewer approval is strictly server-controlled. Ordinary researcher accounts cannot self-approve uploads; an authorized reviewer must approve this SHA-256 digest before inference submission.
              </div>
            ) : upload.uploadId && upload.sha256 && upload.reviewStatus === 'pending_review' ? (
              <div className="flex items-center gap-xs">
                <button
                  type="button"
                  disabled={reviewMutation.isPending}
                  onClick={() =>
                    reviewMutation.mutate({
                      uploadId: upload.uploadId as string,
                      decision: 'approved',
                      expectedSha256: upload.sha256 as string,
                      note: 'Reviewer verified frontal CXR',
                    })
                  }
                  className="flex-1 min-h-10 px-md rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover"
                >
                  Approve Current Upload
                </button>
                <button
                  type="button"
                  disabled={reviewMutation.isPending}
                  onClick={() =>
                    reviewMutation.mutate({
                      uploadId: upload.uploadId as string,
                      decision: 'rejected',
                      expectedSha256: upload.sha256 as string,
                      note: 'Rejected by reviewer',
                    })
                  }
                  className="min-h-10 px-md rounded-sm border border-error text-error font-label text-label-md hover:bg-error-container/30"
                >
                  Reject
                </button>
              </div>
            ) : null}

            <div className="flex items-center justify-between gap-sm pt-xs">
              <Link
                to="/dashboard"
                className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
              >
                Cancel
              </Link>
              <button
                type="button"
                disabled={!canProceed}
                onClick={() => void handleContinue()}
                className={`inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm font-label text-label-lg transition-colors ${
                  canProceed
                    ? 'bg-primary text-on-primary hover:bg-primary-hover'
                    : 'bg-surface-muted text-text-muted cursor-not-allowed'
                }`}
              >
                <span>
                  {createPatientMutation.isPending ? 'Saving Patient...' : 'Continue to Configuration'}
                </span>
                <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
              </button>
            </div>
          </article>
        </section>
      </div>
    </AppShell>
  );
}
