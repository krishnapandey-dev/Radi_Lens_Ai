import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Info,
  Loader2,
  Plus,
  XCircle,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { XaiViewport } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';
import type { ModelId, XAITechnique } from '../../types/radiology';

export function ResultsExplainabilityPage() {
  const { analysisId = '' } = useParams();
  const { job, result, artifacts, isLoading, error } = useAnalysisWithArtifacts(analysisId);

  const modelKeys = (result ? Object.keys(result.predictions) : []) as ModelId[];
  const [selectedModel, setSelectedModel] = useState<ModelId>('densenet121');
  const activeModel = modelKeys.includes(selectedModel) ? selectedModel : modelKeys[0] ?? 'densenet121';

  const modelExplanations = result
    ? result.explanations.filter((e) => e.model_id === activeModel)
    : [];
  const allTechs = Array.from(
    new Set(
      (modelExplanations.length > 0 ? modelExplanations : result?.explanations ?? []).map(
        (e) => e.technique,
      ),
    ),
  ) as XAITechnique[];

  const [selectedTech, setSelectedTech] = useState<XAITechnique>('gradcam');
  const activeTech: XAITechnique | null =
    allTechs.length === 0 ? null : allTechs.includes(selectedTech) ? selectedTech : allTechs[0];

  // Resolve authenticated base radiograph + active XAI artifact URL
  const baseArtifact =
    artifacts.find((a) => a.kind === 'normalized_image') ?? null;
  const baseImagePath =
    baseArtifact?.url ??
    (job?.upload_id ? `/api/v1/uploads/${encodeURIComponent(job.upload_id)}/image` : null);
  const baseImg = useAuthenticatedImage(baseImagePath);

  const activeXaiArtifact = activeTech
    ? artifacts.find(
        (a) =>
          (a.kind === 'xai_overlay' ||
            a.kind === 'xai_heatmap' ||
            a.kind === 'xai_positive_overlay') &&
          a.model_id === activeModel &&
          a.technique === activeTech,
      ) ??
      artifacts.find(
        (a) =>
          (a.kind === 'xai_overlay' || a.kind === 'xai_heatmap') &&
          a.technique === activeTech,
      ) ??
      null
    : null;
  const xaiImg = useAuthenticatedImage(activeXaiArtifact?.url ?? null);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Loading Analysis' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading analysis {analysisId}...</span>
        </div>
      </AppShell>
    );
  }

  if (error?.status === 401 || error?.status === 403) {
    return (
      <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Unauthorized' }]}>
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container">
          <h1 className="font-title text-title-lg mb-xs">Access Denied</h1>
          <p className="font-body text-body-sm">{error.detail}</p>
        </div>
      </AppShell>
    );
  }

  if (!job || error?.status === 404) {
    return (
      <RecordNotFoundState
        recordType="Analysis"
        recordId={analysisId || 'Unknown'}
        backTo="/history"
        backLabel="Return to Analysis History"
      />
    );
  }

  if (job.job_status === 'queued' || job.job_status === 'running') {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'RadiLens', to: '/dashboard' },
          { label: 'Analyses', to: '/history' },
          { label: job.analysis_id },
        ]}
      >
        <div className="bg-surface-card border border-outline rounded-md p-xl flex flex-col items-center gap-sm text-center">
          <Loader2 className="w-8 h-8 animate-spin text-primary" aria-hidden="true" />
          <h1 className="font-title text-title-lg text-on-surface">
            Analysis {job.analysis_id} is {job.job_status}
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Polling FastAPI backend until inference completes...
          </p>
        </div>
      </AppShell>
    );
  }

  if (job.job_status === 'failed' || !result) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'RadiLens', to: '/dashboard' },
          { label: 'Analyses', to: '/history' },
          { label: job.analysis_id },
        ]}
      >
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container space-y-sm">
          <div className="flex items-center gap-xs">
            <XCircle className="w-5 h-5" aria-hidden="true" />
            <h1 className="font-title text-title-lg">Analysis Failed — {job.analysis_id}</h1>
          </div>
          <p className="font-body text-body-sm">
            {job.error || result?.errors?.[0] || 'Inference failed without a result payload.'}
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Start New Analysis
          </Link>
        </div>
      </AppShell>
    );
  }

  const activePrediction = result.predictions[activeModel];
  const activeExplanation =
    result.explanations.find((e) => e.model_id === activeModel && e.technique === activeTech) ??
    result.explanations.find((e) => e.technique === activeTech) ??
    null;

  const techLabelMap: Record<XAITechnique, string> = {
    gradcam: 'Grad-CAM',
    gradcam_plus: 'Grad-CAM++',
    lime: 'LIME',
    shap: 'SHAP',
  };

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'Analyses', to: '/history' },
        { label: job.analysis_id },
      ]}
    >
      {/* Results Header */}
      <div className="bg-surface-card border border-outline rounded-md p-md lg:p-lg shadow-sm flex flex-col lg:flex-row lg:items-center justify-between gap-md">
        <div className="flex flex-col gap-micro">
          <div className="flex flex-wrap items-center gap-xs">
            <h1 className="font-headline text-headline-md text-on-surface font-mono">{job.analysis_id}</h1>
            <StatusBadge
              tone={
                result.status === 'success'
                  ? 'success'
                  : result.status === 'partial_success'
                    ? 'warning'
                    : 'error'
              }
              label={
                result.status === 'success'
                  ? 'Completed'
                  : result.status === 'partial_success'
                    ? 'Partial Success'
                    : 'Failed'
              }
              icon={
                result.status === 'success'
                  ? CheckCircle2
                  : result.status === 'partial_success'
                    ? AlertTriangle
                    : XCircle
              }
            />
            <span className="font-mono text-mono-sm text-on-surface-variant bg-surface-muted px-xs py-micro rounded-xs">
              {job.patient_id ? `Patient: ${job.patient_id}` : 'Standalone'}
            </span>
            <StatusBadge tone="neutral" label="Research Decision Support Only" icon={Info} />
          </div>
          <p className="font-body text-body-sm text-text-muted tabular-nums">
            {result.timestamp_utc.slice(0, 16).replace('T', ' ')} UTC ·{' '}
            <span className="capitalize">{result.mode}</span> Mode · Total latency:{' '}
            {result.total_latency_ms.toLocaleString()} ms · Device: {result.device_used}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-xs">
          <Link
            to={`/reports`}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-md hover:bg-surface-muted"
          >
            <FileText className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>Reports</span>
          </Link>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover"
          >
            <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>Start New Analysis</span>
          </Link>
        </div>
      </div>

      {/* Warnings / Partial Success */}
      {(result.status === 'partial_success' || result.warnings.length > 0 || result.errors.length > 0) && (
        <div className="p-md rounded-sm bg-warning-container/70 border border-warning/30 flex items-start gap-xs" role="status">
          <AlertTriangle className="w-5 h-5 text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
          <div className="font-body text-body-sm text-on-warning-container space-y-micro">
            <span className="font-semibold block">
              {result.status === 'partial_success' ? 'Partial Success Warnings' : 'Execution Notices'}
            </span>
            {[...result.warnings, ...result.errors].map((msg, i) => (
              <p key={i}>{msg}</p>
            ))}
          </div>
        </div>
      )}

      {/* Result Summary Strip */}
      <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-sm" aria-label="Model output summary">
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Selected Model</span>
          <span className="font-mono text-mono-sm text-on-surface">{activeModel}</span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Predicted Class</span>
          {activePrediction?.predicted_class ? (
            <span
              className={`inline-flex items-center px-xs py-micro rounded-full font-label text-label-md mt-micro ${
                activePrediction.predicted_class === 'PNEUMONIA'
                  ? 'bg-error-container text-on-error-container'
                  : 'bg-success-container text-on-success-container'
              }`}
            >
              {activePrediction.predicted_class}
            </span>
          ) : (
            <span className="font-body text-body-sm text-text-muted">Unavailable</span>
          )}
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Pneumonia Score</span>
          <span className="font-title text-title-md text-on-surface tabular-nums">
            {activePrediction?.pneumonia_probability?.toFixed(3) ?? 'N/A'}{' '}
            <span className="text-body-sm text-text-muted font-normal">(raw)</span>
          </span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Normal Score</span>
          <span className="font-title text-title-md text-on-surface tabular-nums">
            {activePrediction?.normal_probability?.toFixed(3) ?? 'N/A'}{' '}
            <span className="text-body-sm text-text-muted font-normal">(raw)</span>
          </span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Applied Threshold</span>
          <span className="font-body text-body-sm text-on-surface tabular-nums">
            {activePrediction?.applied_threshold?.toFixed(2) ?? '0.50'}
          </span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Inference Latency</span>
          <span className="font-body text-body-sm text-on-surface tabular-nums">
            {activePrediction?.latency_ms?.toFixed(1) ?? 0} ms · {activePrediction?.model_version ?? 'v2'}
          </span>
        </div>
      </section>

      <ResultsSubNav analysisId={job.analysis_id} />

      {/* Explainability Workspace */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
        <div className="lg:col-span-8">
          <XaiViewport
            realMode
            imagePreviewUrl={baseImg.objectUrl}
            xaiOverlayUrl={xaiImg.objectUrl}
            availableModels={modelKeys.length > 0 ? modelKeys : ['densenet121']}
            selectedModel={activeModel}
            onSelectModel={setSelectedModel}
            availableTechniques={allTechs}
            selectedTechnique={activeTech}
            onSelectTechnique={setSelectedTech}
            targetClass={activeExplanation?.explained_target_class ?? activePrediction?.predicted_class ?? 'PNEUMONIA'}
          />
        </div>

        <aside className="lg:col-span-4 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Explanation Metadata</h2>
          {activeExplanation ? (
            <>
              <dl className="space-y-sm font-body text-body-sm">
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Model Architecture</dt>
                  <dd className="font-mono text-mono-sm text-on-surface">{activeExplanation.model_id}</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Technique</dt>
                  <dd className="font-medium text-on-surface">{techLabelMap[activeExplanation.technique]}</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Explained Target</dt>
                  <dd className="font-mono text-mono-sm text-on-surface">{activeExplanation.explained_target_class}</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Execution Time</dt>
                  <dd className="tabular-nums text-on-surface">{activeExplanation.execution_time_ms?.toFixed(1) ?? 0} ms</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Preprocessing</dt>
                  <dd className="text-on-surface">{activeExplanation.preprocessing_provenance ?? '224×224'}</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Observed Coverage</dt>
                  <dd className="tabular-nums text-on-surface">
                    {activeExplanation.observed_region_coverage !== null
                      ? `${Math.round(activeExplanation.observed_region_coverage * 100)}% aligned`
                      : 'N/A'}
                  </dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Quality / Fidelity</dt>
                  <dd className="tabular-nums text-on-surface">
                    {activeExplanation.surrogate_fidelity?.r2_score !== undefined
                      ? `Surrogate R² = ${activeExplanation.surrogate_fidelity.r2_score}`
                      : activeExplanation.surrogate_fidelity?.additivity_error !== undefined
                        ? `Additivity err = ${activeExplanation.surrogate_fidelity.additivity_error}`
                        : 'N/A (Gradient-based)'}
                  </dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Saved Artifacts</dt>
                  <dd className="tabular-nums text-on-surface">{artifacts.length} file(s)</dd>
                </div>
              </dl>

              <div className="p-sm rounded-sm bg-surface border border-outline">
                <span className="font-label text-label-md text-on-surface block mb-micro">
                  Scientific Limitations
                </span>
                <p className="font-body text-body-sm text-on-surface-variant">
                  {activeExplanation.scientific_limitations[0] ??
                    activeExplanation.attribution_disclaimer}
                </p>
              </div>
            </>
          ) : (
            <p className="font-body text-body-sm text-text-muted">
              No explanation artifact was generated in this run.
            </p>
          )}
        </aside>
      </section>
    </AppShell>
  );
}
