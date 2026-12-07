import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowRight,
  Ban,
  CheckCircle2,
  FolderOpen,
  Loader2,
  RefreshCw,
  Search,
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
  fetchUpload,
  listBackendPatients,
  submitUploadReview,
  uploadRadiograph,
} from '../../services/apiClient';
import type { PatientGender, PublicUploadResponse } from '../../types/radiology';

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
    newPatientName,
    setNewPatientName,
    newPatientAge,
    setNewPatientAge,
    newPatientGender,
    setNewPatientGender,
  } = useStudio();

  const [patientSearch, setPatientSearch] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [patientError, setPatientError] = useState<string | null>(null);

  const authPreview = useAuthenticatedImage(upload.imageUrl);

  const patientsQuery = useQuery({
    queryKey: ['patients', user?.id],
    queryFn: ({ signal }) => listBackendPatients({ limit: 100, offset: 0, signal }),
    enabled: Boolean(user?.id),
  });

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
        // Ignore transient poll errors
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
    },
    onError: (err: unknown) => {
      const detail =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : 'This image could not be processed.';
      setUpload((prev) => ({
        ...prev,
        sourceType: 'rejected_demo',
        uploadId: null,
        imageUrl: null,
        isUploading: false,
        validationError: detail,
        uploadError: detail,
        sha256: null,
        sha256Preview: '',
      }));
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (uploadId: string) => deleteUpload(uploadId),
    onSuccess: () => resetUpload(),
    onError: (err: unknown) => {
      const detail = err instanceof ApiError ? err.detail : 'Unable to remove image.';
      setUpload((prev) => ({ ...prev, uploadError: detail }));
    },
  });

  const reviewMutation = useMutation({
    mutationFn: (params: {
      uploadId: string;
      decision: 'approved' | 'rejected';
      expectedSha256: string;
    }) =>
      submitUploadReview(params.uploadId, {
        decision: params.decision,
        expected_sha256: params.expectedSha256,
        note: 'Confirmed frontal chest X-ray',
      }),
    onSuccess: (updated) => {
      setUpload((prev) => ({
        ...prev,
        reviewStatus: updated.review_status,
        reviewedSha256: updated.reviewed_sha256,
        reviewerNote: updated.reviewer_note,
        reviewerAcknowledged: updated.review_status === 'approved',
      }));
    },
  });

  const createPatientMutation = useMutation({
    mutationFn: () => {
      const ageNum = newPatientAge.trim() ? Number(newPatientAge.trim()) : null;
      return createBackendPatient({
        full_name: newPatientName.trim(),
        age_years: ageNum !== null && !Number.isNaN(ageNum) ? ageNum : null,
        gender: newPatientGender,
        age_band:
          ageNum !== null && !Number.isNaN(ageNum) ? `${ageNum} yrs` : 'Unspecified',
        sex:
          newPatientGender === 'Female'
            ? 'F'
            : newPatientGender === 'Male'
              ? 'M'
              : 'Unspecified',
      });
    },
    onSuccess: (created) => {
      setPatientError(null);
      setSelectedPatientId(created.patient_id);
      setLinkageMode('existing');
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
    onError: (err: unknown) => {
      setPatientError(err instanceof ApiError ? err.detail : 'Unable to save patient details.');
    },
  });

  const backendPatients = patientsQuery.data?.items ?? [];
  const activePatients = backendPatients.filter((p) => p.status !== 'Archived');
  const filteredPatients = activePatients.filter((p) => {
    const q = patientSearch.trim().toLowerCase();
    if (!q) return true;
    return (
      p.patient_id.toLowerCase().includes(q) ||
      (p.full_name ?? '').toLowerCase().includes(q)
    );
  });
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
        validationError: 'Please upload a frontal chest X-ray in JPEG or PNG format.',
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
          validationError: check.error || 'This image could not be processed.',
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
        validationError: 'This image could not be processed. Please upload a valid JPEG or PNG chest X-ray.',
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
      if (!newPatientName.trim()) {
        setPatientError('Please enter the patient name.');
        return;
      }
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
    (linkageMode === 'new' && newPatientName.trim().length > 0);
  const canProceed = hasValidUpload && patientValid && !createPatientMutation.isPending;

  const statusLabel = upload.validationError
    ? 'This image could not be processed'
    : upload.reviewStatus === 'approved'
      ? 'Image ready for analysis'
      : upload.reviewStatus === 'rejected'
        ? 'Please upload a frontal chest X-ray'
        : 'This image requires additional confirmation';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'X-ray Analysis' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">X-ray Analysis</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Step 1 of 4: Upload a frontal chest X-ray and choose whether to link it to a patient.
          </p>
        </div>
        <StudioStepper currentStep={1} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg">
        {/* Left 7 cols: Spacious Chest X-ray Upload & Preview */}
        <section className="lg:col-span-7 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between gap-sm">
              <h2 className="font-title text-title-lg text-on-surface">Chest X-ray Image</h2>
              <span className="font-label text-label-md text-text-muted">JPEG or PNG</span>
            </div>

            {!upload.uploadId && !upload.isUploading && (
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
                className={`border-2 border-dashed rounded-md p-xl text-center flex flex-col items-center gap-sm transition-colors ${
                  dragActive ? 'border-primary bg-primary-container/20' : 'border-outline-strong bg-surface'
                }`}
              >
                <div className="w-12 h-12 rounded-full bg-primary-container text-primary flex items-center justify-center">
                  <Upload className="w-6 h-6" aria-hidden="true" />
                </div>
                <p className="font-title text-title-md text-on-surface">
                  Drag and drop a frontal chest X-ray here
                </p>
                <p className="font-body text-body-sm text-on-surface-variant">
                  Supported formats: JPEG and PNG frontal chest radiographs.
                </p>
                <label className="mt-xs inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-surface-card border border-outline text-on-surface font-label text-label-lg hover:bg-surface-muted cursor-pointer">
                  <FolderOpen className="w-[18px] h-[18px]" aria-hidden="true" />
                  <span>Browse Files</span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png"
                    className="sr-only"
                    onChange={(e) => {
                      const selected = e.target.files?.[0];
                      if (selected) handleFile(selected);
                    }}
                  />
                </label>
              </div>
            )}

            {upload.isUploading && (
              <div className="border border-outline rounded-md p-xl bg-surface flex flex-col items-center justify-center gap-sm">
                <Loader2 className="w-8 h-8 animate-spin text-primary" aria-hidden="true" />
                <p className="font-body text-body-md text-on-surface">Uploading and checking chest X-ray...</p>
              </div>
            )}

            {upload.validationError && (
              <div
                className="border border-error/40 rounded-md p-md bg-error-container/40 flex flex-col gap-xs"
                role="alert"
              >
                <div className="flex items-center gap-xs text-on-error-container font-title text-title-md">
                  <Ban className="w-5 h-5" aria-hidden="true" />
                  <span>This image could not be processed</span>
                </div>
                <p className="font-body text-body-sm text-on-error-container">{upload.validationError}</p>
              </div>
            )}

            {upload.uploadId && !upload.validationError && (
              <div className="flex flex-col gap-md">
                <div className="w-full h-80 sm:h-96 rounded-md bg-viewer-canvas overflow-hidden border border-outline flex items-center justify-center">
                  {authPreview.loading ? (
                    <Loader2 className="w-6 h-6 animate-spin text-text-muted" aria-hidden="true" />
                  ) : authPreview.objectUrl ? (
                    <img
                      src={authPreview.objectUrl}
                      alt={upload.fileName}
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <span className="text-body-sm text-text-muted">Loading preview...</span>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-sm">
                  <div className="flex items-center gap-xs">
                    <StatusBadge
                      tone={
                        upload.reviewStatus === 'approved'
                          ? 'success'
                          : upload.reviewStatus === 'rejected'
                            ? 'error'
                            : 'warning'
                      }
                      label={statusLabel}
                      icon={upload.reviewStatus === 'approved' ? CheckCircle2 : AlertCircle}
                    />
                  </div>

                  <div className="flex items-center gap-md">
                    <label className="inline-flex items-center gap-micro font-label text-label-md text-primary hover:underline cursor-pointer">
                      <RefreshCw className="w-4 h-4" aria-hidden="true" />
                      <span>Replace Image</span>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/jpeg,image/png"
                        className="sr-only"
                        onChange={(e) => {
                          const selected = e.target.files?.[0];
                          if (selected) handleFile(selected);
                        }}
                      />
                    </label>
                    <button
                      type="button"
                      disabled={deleteMutation.isPending}
                      onClick={handleRemove}
                      className="inline-flex items-center gap-micro font-label text-label-md text-error hover:underline"
                    >
                      <Trash2 className="w-4 h-4" aria-hidden="true" />
                      <span>{deleteMutation.isPending ? 'Removing...' : 'Remove Image'}</span>
                    </button>
                  </div>
                </div>

                {profile?.is_reviewer && upload.reviewStatus === 'pending_review' && upload.sha256 && (
                  <div className="p-sm rounded-sm bg-surface border border-outline flex flex-wrap items-center justify-between gap-sm">
                    <span className="font-body text-body-sm text-on-surface-variant">
                      Reviewer confirmation required before analysis:
                    </span>
                    <div className="flex items-center gap-xs">
                      <button
                        type="button"
                        disabled={reviewMutation.isPending}
                        onClick={() =>
                          reviewMutation.mutate({
                            uploadId: upload.uploadId as string,
                            decision: 'approved',
                            expectedSha256: upload.sha256 as string,
                          })
                        }
                        className="min-h-9 px-md rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover"
                      >
                        Confirm Frontal X-ray
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </article>
        </section>

        {/* Right 5 cols: Patient Linkage */}
        <section className="lg:col-span-5 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div>
              <h2 className="font-title text-title-lg text-on-surface">Patient Information</h2>
              <p className="font-body text-body-sm text-on-surface-variant">
                Link this chest X-ray to a patient or run a standalone analysis.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-xs" role="radiogroup" aria-label="Patient linkage">
              {[
                {
                  value: 'standalone' as const,
                  title: 'Standalone Analysis',
                  desc: 'Analyze without linking to a patient record',
                },
                {
                  value: 'existing' as const,
                  title: 'Existing Patient',
                  desc: 'Search and select an existing patient',
                },
                {
                  value: 'new' as const,
                  title: 'New Patient',
                  desc: 'Enter patient name, age, and gender',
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
                    placeholder="Search by patient name or ID..."
                    className="w-full min-h-10 pl-9 pr-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                  />
                </label>
                <div className="max-h-48 overflow-y-auto flex flex-col gap-micro">
                  {patientsQuery.isLoading ? (
                    <p className="text-body-sm text-text-muted py-xs">Loading patients...</p>
                  ) : filteredPatients.length === 0 ? (
                    <p className="text-body-sm text-text-muted py-xs">
                      No matching patients found.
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
                            <span className="font-medium text-body-sm text-on-surface block">
                              {pt.full_name || pt.patient_id}
                            </span>
                            <span className="text-xs text-text-muted">
                              {pt.patient_id}
                              {pt.age_years !== null && pt.age_years !== undefined ? ` · ${pt.age_years} yrs` : ''}
                              {pt.gender ? ` · ${pt.gender}` : ''}
                            </span>
                          </div>
                          <span className="text-xs text-text-muted tabular-nums">
                            {pt.analysis_count} analyses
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
                  <span className="font-label text-label-md text-on-surface">Patient Name</span>
                  <input
                    type="text"
                    value={newPatientName}
                    onChange={(e) => setNewPatientName(e.target.value)}
                    placeholder="e.g., Rohan Sharma"
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                  />
                </label>
                <div className="grid grid-cols-2 gap-xs">
                  <label className="flex flex-col gap-micro">
                    <span className="font-label text-label-md text-on-surface">Age (years)</span>
                    <input
                      type="number"
                      min={0}
                      max={130}
                      value={newPatientAge}
                      onChange={(e) => setNewPatientAge(e.target.value)}
                      placeholder="45"
                      className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                    />
                  </label>
                  <label className="flex flex-col gap-micro">
                    <span className="font-label text-label-md text-on-surface">Gender</span>
                    <select
                      value={newPatientGender}
                      onChange={(e) => setNewPatientGender(e.target.value as PatientGender)}
                      className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm"
                    >
                      <option value="Unspecified">Unspecified</option>
                      <option value="Female">Female</option>
                      <option value="Male">Male</option>
                      <option value="Other">Other</option>
                    </select>
                  </label>
                </div>
                {patientError && <p className="text-xs text-error">{patientError}</p>}
              </div>
            )}

            <div className="flex items-center justify-between gap-sm pt-sm border-t border-outline">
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
                  {createPatientMutation.isPending ? 'Saving...' : 'Continue'}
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
