import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, ArrowRight, Ban, CheckCircle2, Clock, Info, Loader2, Play } from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useAuth } from '../../context/AuthContext';
import { useStudio } from '../../context/StudioContext';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';
import { validateAnalysisRequest, validateStudioPrerequisites } from '../../services/analysisService';
import { ApiError, fetchAnalysisJob, submitAnalysis } from '../../services/apiClient';
import type { AnalysisJobResponse } from '../../types/radiology';

export function StudioReviewPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const {
    upload,
    activeJobId,
    setActiveJobId,
    linkageMode,
    selectedPatientId,
    newPatientAlias,
    config,
  } = useStudio();

  const authPreview = useAuthenticatedImage(upload.imageUrl);

  const validation = validateAnalysisRequest(config);
  const prereqs = validateStudioPrerequisites({
    upload,
    linkageMode,
    selectedPatientId,
    newPatientAlias,
    patients: selectedPatientId ? [{ id: selectedPatientId }] : [],
    config,
  });

  const isApproved =
    upload.reviewStatus === 'approved' &&
    Boolean(upload.sha256) &&
    upload.reviewedSha256 === upload.sha256;

  const canSubmit = prereqs.valid && isApproved;

  const patientScope =
    linkageMode === 'standalone'
      ? 'Standalone (no patient linked)'
      : linkageMode === 'existing'
        ? selectedPatientId
        : newPatientAlias;

  const submitMutation = useMutation({
    mutationFn: () =>
      submitAnalysis({
        upload_id: upload.uploadId as string,
        patient_id:
          linkageMode === 'standalone'
            ? null
            : linkageMode === 'existing'
              ? selectedPatientId
              : newPatientAlias.trim().toUpperCase(),
        mode: config.mode,
        model_ids: config.model_ids,
        primary_model_id: config.primary_model_id,
        explanations: config.explanations,
        run_segmentation: config.run_segmentation,
        use_lung_focused_input: config.use_lung_focused_input,
        target_class_index: config.target_class_index,
        save_artifacts: config.save_artifacts,
        compute_attribution_proxy: config.compute_attribution_proxy,
        attribution_proxy_threshold: config.attribution_proxy_threshold,
      }),
    onSuccess: (job: AnalysisJobResponse) => {
      setActiveJobId(job.analysis_id);
      queryClient.setQueryData(['analysis', user?.id, job.analysis_id], job);
      void queryClient.invalidateQueries({ queryKey: ['analyses', user?.id] });
    },
  });

  const jobQuery = useQuery({
    queryKey: ['analysis', user?.id, activeJobId],
    queryFn: ({ signal }) => fetchAnalysisJob(activeJobId as string, signal),
    enabled: Boolean(user?.id && activeJobId),
    retry: (failureCount, error) => {
      if (error instanceof ApiError && [401, 403, 404].includes(error.status)) {
        return false;
      }
      return failureCount < 2;
    },
    refetchInterval: (query) => {
      if (query.state.error) return false;
      const status = query.state.data?.job_status;
      if (status === 'queued' || status === 'running') {
        return 1500;
      }
      return false;
    },
  });

  const activeJob = jobQuery.data ?? submitMutation.data ?? null;
  const jobStatus = activeJob?.job_status ?? null;
  const isTerminalSuccess = jobStatus === 'completed' || jobStatus === 'partial_success';
  const isTerminalFailure = jobStatus === 'failed';
  const isRunningOrQueued = jobStatus === 'queued' || jobStatus === 'running';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'AI Diagnostic Studio', to: '/studio/upload' },
        { label: 'Review & Execute' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            Review &amp; Real Inference Execution
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Step 3 of 4: Verify the uploaded radiograph, trusted review status, and model parameters before submitting to the FastAPI inference worker.
          </p>
        </div>
        <StudioStepper currentStep={3} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg">
        {/* Left: Configuration Summary */}
        <article className="lg:col-span-7 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Submitted Configuration</h2>

          <div className="flex flex-col sm:flex-row gap-md p-sm rounded-sm bg-surface border border-outline">
            <div className="w-24 h-24 rounded-sm bg-viewer-canvas border border-outline overflow-hidden shrink-0 flex items-center justify-center">
              {authPreview.loading ? (
                <Loader2 className="w-5 h-5 animate-spin text-text-muted" aria-hidden="true" />
              ) : authPreview.objectUrl ? (
                <img
                  src={authPreview.objectUrl}
                  alt={upload.fileName || 'Uploaded radiograph'}
                  className="w-full h-full object-contain"
                />
              ) : (
                <span className="text-xs text-text-muted text-center px-xs">No image</span>
              )}
            </div>
            <div className="flex-1 min-w-0 space-y-micro font-body text-body-sm">
              <div className="flex items-center justify-between gap-xs">
                <span className="font-mono text-mono-sm text-on-surface truncate">
                  {upload.fileName || 'No radiograph uploaded'}
                </span>
                <StatusBadge
                  tone={isApproved ? 'success' : upload.reviewStatus === 'rejected' ? 'error' : 'warning'}
                  label={
                    isApproved
                      ? 'Approved'
                      : upload.reviewStatus === 'rejected'
                        ? 'Rejected'
                        : 'Pending Review'
                  }
                  icon={isApproved ? CheckCircle2 : upload.reviewStatus === 'rejected' ? Ban : Clock}
                />
              </div>
              <div className="text-text-muted">
                Upload ID: <span className="font-mono text-on-surface">{upload.uploadId ?? '—'}</span> · Patient:{' '}
                <span className="font-mono text-on-surface">{patientScope}</span>
              </div>
              <div className="text-xs font-mono text-text-muted break-all">
                SHA-256: {upload.sha256 ?? '—'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm font-body text-body-sm">
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Mode &amp; Models</span>
              <span className="font-medium text-on-surface">
                {config.mode.toUpperCase()} · {validation.selectedModels.join(', ')}
              </span>
            </div>
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Explainability &amp; Segmentation</span>
              <span className="font-medium text-on-surface">
                {config.explanations.length > 0 ? config.explanations.join(', ') : 'None'} · Seg:{' '}
                {config.run_segmentation ? 'On' : 'Off'}
              </span>
            </div>
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Classification Input</span>
              <span className="font-medium text-on-surface">
                {config.use_lung_focused_input ? 'Lung-focused' : 'Original frontal CXR'}
              </span>
            </div>
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Artifacts &amp; Attribution Proxy</span>
              <span className="font-medium text-on-surface">
                Artifacts: {config.save_artifacts ? 'Saved to R2' : 'Off'} · Proxy:{' '}
                {config.compute_attribution_proxy ? `On (${config.attribution_proxy_threshold})` : 'Off'}
              </span>
            </div>
          </div>

          {!isApproved && (
            <div className="p-sm rounded-sm bg-warning-container/40 border border-warning/40 text-on-surface text-body-sm flex items-start gap-xs">
              <AlertCircle className="w-4 h-4 mt-micro shrink-0 text-warning" aria-hidden="true" />
              <span>
                This upload cannot be submitted for inference until an authorized reviewer approves its SHA-256 digest in Step 1.
              </span>
            </div>
          )}

          {!prereqs.valid && (
            <div className="p-sm rounded-sm bg-error-container text-on-error-container font-body text-body-sm">
              <ul className="list-disc pl-md space-y-micro">
                {prereqs.issues.map((issue) => (
                  <li key={issue}>{issue}</li>
                ))}
              </ul>
            </div>
          )}

          {submitMutation.isError && (
            <div className="p-sm rounded-sm bg-error-container text-on-error-container font-body text-body-sm flex items-start gap-xs">
              <AlertCircle className="w-4 h-4 mt-micro shrink-0" aria-hidden="true" />
              <span>
                {submitMutation.error instanceof ApiError
                  ? submitMutation.error.detail
                  : 'Failed to submit analysis job.'}
              </span>
            </div>
          )}

          <div className="flex items-center justify-between gap-sm pt-xs border-t border-outline">
            <Link
              to="/studio/configure"
              className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
            >
              Back to Configure
            </Link>
            <button
              type="button"
              disabled={!canSubmit || submitMutation.isPending || isRunningOrQueued}
              onClick={() => submitMutation.mutate()}
              className={`inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm font-label text-label-lg transition-colors ${
                canSubmit && !submitMutation.isPending && !isRunningOrQueued
                  ? 'bg-primary text-on-primary hover:bg-primary-hover'
                  : 'bg-surface-muted text-text-muted cursor-not-allowed'
              }`}
            >
              {submitMutation.isPending || isRunningOrQueued ? (
                <Loader2 className="w-[18px] h-[18px] animate-spin" aria-hidden="true" />
              ) : (
                <Play className="w-[18px] h-[18px]" aria-hidden="true" />
              )}
              <span>
                {submitMutation.isPending
                  ? 'Submitting...'
                  : isRunningOrQueued
                    ? 'Inference Running...'
                    : 'Submit Real Analysis'}
              </span>
            </button>
          </div>
        </article>

        {/* Right: Real Job Lifecycle & Polling Status */}
        <article className="lg:col-span-5 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center justify-between gap-xs">
            <h2 className="font-title text-title-lg text-on-surface">Execution Status</h2>
            {jobStatus && (
              <StatusBadge
                tone={
                  jobStatus === 'completed'
                    ? 'success'
                    : jobStatus === 'partial_success'
                      ? 'warning'
                      : jobStatus === 'failed'
                        ? 'error'
                        : 'neutral'
                }
                label={jobStatus.replace('_', ' ')}
                icon={isRunningOrQueued ? Loader2 : isTerminalFailure ? Ban : CheckCircle2}
              />
            )}
          </div>

          {!activeJob ? (
            <div className="p-md rounded-sm bg-surface border border-outline text-body-sm text-text-muted flex items-start gap-xs">
              <Info className="w-4 h-4 mt-micro shrink-0" aria-hidden="true" />
              <span>
                Submit the approved radiograph to queue real PyTorch classification, lung segmentation, and XAI artifact generation.
              </span>
            </div>
          ) : (
            <div className="space-y-sm font-body text-body-sm">
              <div className="p-sm rounded-sm bg-surface border border-outline space-y-micro">
                <div className="flex justify-between">
                  <span className="text-text-muted">Analysis ID</span>
                  <span className="font-mono text-mono-sm text-on-surface">{activeJob.analysis_id}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-muted">Submitted</span>
                  <span className="text-on-surface">{activeJob.submitted_at}</span>
                </div>
                {activeJob.started_at && (
                  <div className="flex justify-between">
                    <span className="text-text-muted">Started</span>
                    <span className="text-on-surface">{activeJob.started_at}</span>
                  </div>
                )}
                {activeJob.completed_at && (
                  <div className="flex justify-between">
                    <span className="text-text-muted">Completed</span>
                    <span className="text-on-surface">{activeJob.completed_at}</span>
                  </div>
                )}
              </div>

              {isRunningOrQueued && (
                <div className="p-sm rounded-sm bg-primary-container/25 border border-primary/30 text-on-surface flex items-center gap-xs">
                  <Loader2 className="w-4 h-4 animate-spin text-primary shrink-0" aria-hidden="true" />
                  <span>
                    Polling backend job status ({jobStatus}) — progress is reported directly by the inference worker without simulated timers.
                  </span>
                </div>
              )}

              {isTerminalFailure && (
                <div className="p-sm rounded-sm bg-error-container text-on-error-container">
                  <p className="font-semibold">Analysis Failed</p>
                  <p className="mt-micro">
                    {activeJob.error || activeJob.result?.errors?.[0] || 'Inference failed.'}
                  </p>
                </div>
              )}

              {isTerminalSuccess && (
                <div className="flex flex-col gap-sm">
                  <div className="p-sm rounded-sm bg-success-container/40 border border-success/30 text-on-surface">
                    {jobStatus === 'partial_success'
                      ? 'Analysis completed with partial warnings. Inspect results and warnings below.'
                      : 'Analysis completed and artifacts persisted to private storage.'}
                  </div>
                  <button
                    type="button"
                    onClick={() => navigate(`/results/${activeJob.analysis_id}`)}
                    className="w-full inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
                  >
                    <span>Open Results &amp; Explainability</span>
                    <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>
          )}
        </article>
      </div>
    </AppShell>
  );
}
