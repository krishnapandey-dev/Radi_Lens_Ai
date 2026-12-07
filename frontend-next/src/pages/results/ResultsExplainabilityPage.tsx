import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  FileText,
  Info,
  Loader2,
  Plus,
  XCircle,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { XaiViewport } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';
import { generateBackendReport } from '../../services/apiClient';
import type { ModelId, XAITechnique } from '../../types/radiology';

const MODEL_DISPLAY: Record<string, string> = {
  davit_tiny: 'DaViT-Tiny',
  densenet121: 'DenseNet121',
  resnet18: 'ResNet18',
  vgg16: 'VGG16',
};

const TECH_META: Record<XAITechnique, { label: string; methodType: string }> = {
  gradcam: { label: 'Grad-CAM', methodType: 'Gradient-based visual explanation' },
  gradcam_plus: { label: 'Grad-CAM++', methodType: 'Gradient-based visual explanation' },
  lime: { label: 'LIME', methodType: 'Perturbation-based local surrogate explanation' },
  shap: { label: 'SHAP', methodType: 'PartitionExplainer perturbation approximation' },
};

export function ResultsExplainabilityPage() {
  const { analysisId = '' } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { job, result, artifacts, isLoading, isArtifactsLoading, error } =
    useAnalysisWithArtifacts(analysisId);
  const { getPatientDisplay } = usePatientNameMap();

  const modelKeys = (result ? Object.keys(result.predictions) : []) as ModelId[];
  const defaultModel: ModelId = modelKeys.includes('davit_tiny')
    ? 'davit_tiny'
    : modelKeys[0] ?? 'davit_tiny';
  const [selectedModel, setSelectedModel] = useState<ModelId>(defaultModel);
  const activeModel = modelKeys.includes(selectedModel) ? selectedModel : defaultModel;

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

  const baseArtifact = artifacts.find((a) => a.kind === 'normalized_image') ?? null;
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

  const reportMutation = useMutation({
    mutationFn: () => generateBackendReport({ analysis_id: analysisId }),
    onSuccess: (rep) => {
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
      navigate(`/reports/${rep.report_id}/preview`);
    },
  });

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Results' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading analysis results...</span>
        </div>
      </AppShell>
    );
  }

  if (error?.status === 401 || error?.status === 403) {
    return (
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Unauthorized' }]}>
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
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Analysis in Progress' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex flex-col items-center gap-sm text-center">
          <Loader2 className="w-8 h-8 animate-spin text-primary" aria-hidden="true" />
          <h1 className="font-title text-title-lg text-on-surface">
            {job.progress_stage || 'Analyzing the image...'}
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Results will appear automatically when processing completes.
          </p>
        </div>
      </AppShell>
    );
  }

  if (job.job_status === 'failed' || !result) {
    return (
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Analysis Failed' }]}>
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container space-y-sm">
          <div className="flex items-center gap-xs">
            <XCircle className="w-5 h-5" aria-hidden="true" />
            <h1 className="font-title text-title-lg">Inconclusive / Analysis Failed</h1>
          </div>
          <p className="font-body text-body-sm">
            {job.error || result?.errors?.[0] || 'This image could not be analyzed reliably.'}
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Upload Another X-ray
          </Link>
        </div>
      </AppShell>
    );
  }

  const primaryModelId: ModelId = modelKeys.includes('davit_tiny')
    ? 'davit_tiny'
    : modelKeys[0] ?? 'davit_tiny';
  const primaryPrediction = result.predictions[primaryModelId];
  const activePrediction = result.predictions[activeModel];
  const activeExplanation =
    result.explanations.find((e) => e.model_id === activeModel && e.technique === activeTech) ??
    result.explanations.find((e) => e.technique === activeTech) ??
    null;

  const headlineClass = primaryPrediction?.predicted_class;
  const headlineText =
    headlineClass === 'PNEUMONIA'
      ? 'Pneumonia suspected by AI.'
      : headlineClass === 'NORMAL'
        ? 'No pneumonia detected by AI.'
        : 'Inconclusive AI assessment.';

  const pneuScore = primaryPrediction?.pneumonia_probability ?? 0;
  const normScore = primaryPrediction?.normal_probability ?? 0;
  const modeLabel = result.mode === 'deep' ? 'Deep Analysis' : result.mode === 'quick' ? 'Quick Analysis' : `${result.mode} Analysis`;

  const pneuVotes = result.comparison?.vote_counts?.PNEUMONIA ?? 0;
  const normVotes = result.comparison?.vote_counts?.NORMAL ?? 0;
  const isTwoTwoSplit = pneuVotes === 2 && normVotes === 2;
  const agreementLabel = !result.comparison || modelKeys.length <= 1
    ? 'Single-Model Run'
    : result.comparison.unanimous_agreement
      ? `Unanimous (${pneuVotes > 0 ? `${pneuVotes} Pneumonia` : `${normVotes} Normal`})`
      : isTwoTwoSplit
        ? '2–2 Model Split (Disagreement)'
        : `Partial Disagreement (${pneuVotes} Pneumonia, ${normVotes} Normal)`;

  const raleExt = result.severity?.rale_inspired_extent ?? null;
  const raleSummary =
    raleExt?.status === 'success' && raleExt.total_extent_score !== null
      ? `${raleExt.total_extent_score} / 16 (${raleExt.attention_extent_level ?? 'Experimental'})`
      : result.severity?.rale_inspired_score_out_of_16 !== null &&
          result.severity?.rale_inspired_score_out_of_16 !== undefined
        ? `${result.severity.rale_inspired_score_out_of_16.toFixed(1)} / 16 (Experimental)`
        : 'Unavailable';
  const attentionCoverageSummary =
    raleExt?.status === 'success' && raleExt.overall_attention_coverage_percentage !== null
      ? `${raleExt.overall_attention_coverage_percentage.toFixed(1)}%`
      : null;
  const severitySummary =
    result.severity?.severity_category &&
    result.severity.severity_category !== 'UNAVAILABLE_EXPERIMENTAL'
      ? result.severity.severity_category
      : 'Unavailable';
  const regAttr = activeExplanation?.regional_attribution ?? null;
  const explainedTarget = activeExplanation?.explained_target_class ?? headlineClass ?? 'PNEUMONIA';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'History', to: '/history' },
        { label: job.patient_id ? getPatientDisplay(job.patient_id) : 'Standalone Analysis' },
      ]}
    >
      {/* Primary Assessment Header */}
      <div className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col lg:flex-row lg:items-center justify-between gap-md">
        <div className="space-y-xs">
          <div className="flex flex-wrap items-center gap-xs">
            <StatusBadge
              tone={
                headlineClass === 'PNEUMONIA'
                  ? 'warning'
                  : headlineClass === 'NORMAL'
                    ? 'success'
                    : 'neutral'
              }
              label={headlineText}
              icon={headlineClass === 'PNEUMONIA' ? AlertTriangle : CheckCircle2}
            />
            <span className="font-label text-label-md text-on-surface-variant bg-surface-muted px-xs py-micro rounded-xs capitalize">
              {modeLabel}
            </span>
            {result.status === 'partial_success' && (
              <StatusBadge tone="warning" label="Partial Results" icon={AlertTriangle} />
            )}
          </div>
          <h1 className="font-headline text-headline-md text-on-surface">{headlineText}</h1>
          <p className="font-body text-body-sm text-text-muted">
            {job.patient_id ? `${getPatientDisplay(job.patient_id)} (${job.patient_id})` : 'Standalone Analysis'} ·{' '}
            {result.timestamp_utc.slice(0, 16).replace('T', ' ')} UTC
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-xs">
          <button
            type="button"
            disabled={reportMutation.isPending}
            onClick={() => reportMutation.mutate()}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-md hover:bg-surface-muted"
          >
            <FileText className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>{reportMutation.isPending ? 'Generating PDF...' : 'Generate PDF Report'}</span>
          </button>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover"
          >
            <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>New Analysis</span>
          </Link>
        </div>
      </div>

      {/* Concise Safety Statement */}
      <div className="px-md py-xs rounded-sm bg-surface border border-outline flex items-center gap-xs text-body-sm text-on-surface-variant">
        <Info className="w-4 h-4 text-primary shrink-0" aria-hidden="true" />
        <span>
          AI-generated analysis, not a diagnosis. Not clinically validated. Please consult a qualified medical professional.
        </span>
      </div>

      {/* Model Disagreement Notice */}
      {result.comparison && result.comparison.unanimous_agreement === false && (
        <div className="p-md rounded-sm bg-warning-container/60 border border-warning/30 flex items-start gap-xs" role="status">
          <AlertTriangle className="w-5 h-5 text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
          <p className="font-body text-body-sm text-on-warning-container">
            <strong>{isTwoTwoSplit ? '2–2 Model Split:' : 'Models Disagreed:'}</strong>{' '}
            {isTwoTwoSplit
              ? `2 models predicted PNEUMONIA and 2 models predicted NORMAL. The primary assessment reflects ${MODEL_DISPLAY[primaryModelId] ?? primaryModelId} and should not be interpreted as unanimous agreement.`
              : 'Individual AI models produced different assessments on this chest X-ray. Review the Model Comparison tab for details.'}
          </p>
        </div>
      )}

      {/* Simple Horizontal Score Comparison */}
      <section className="bg-surface-card border border-outline rounded-md p-md shadow-sm grid grid-cols-1 md:grid-cols-2 gap-md">
        <div>
          <div className="flex justify-between text-body-sm mb-micro">
            <span className="font-medium text-on-surface">Pneumonia Model Score ({MODEL_DISPLAY[primaryModelId] ?? primaryModelId})</span>
            <span className="font-semibold tabular-nums">{(pneuScore * 100).toFixed(1)}%</span>
          </div>
          <div className="w-full h-2.5 bg-surface-muted rounded-full overflow-hidden">
            <div className="h-full bg-error rounded-full" style={{ width: `${Math.round(pneuScore * 100)}%` }} />
          </div>
        </div>
        <div>
          <div className="flex justify-between text-body-sm mb-micro">
            <span className="font-medium text-on-surface">Normal-Class Model Score</span>
            <span className="font-semibold tabular-nums">{(normScore * 100).toFixed(1)}%</span>
          </div>
          <div className="w-full h-2.5 bg-surface-muted rounded-full overflow-hidden">
            <div className="h-full bg-success rounded-full" style={{ width: `${Math.round(normScore * 100)}%` }} />
          </div>
        </div>
      </section>

      <ResultsSubNav analysisId={job.analysis_id} />

      {/* Visual Explanations Workspace */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
        <div className="lg:col-span-8">
          {baseImg.loading || isArtifactsLoading || xaiImg.loading ? (
            <div className="bg-viewer-canvas text-on-viewer-canvas rounded-md p-2xl border border-outline-strong flex flex-col items-center justify-center gap-sm min-h-80">
              <Loader2 className="w-7 h-7 animate-spin text-primary" aria-hidden="true" />
              <span className="text-body-sm">Loading chest X-ray and visual explanation...</span>
            </div>
          ) : (
            <XaiViewport
              realMode
              imagePreviewUrl={baseImg.objectUrl}
              xaiOverlayUrl={xaiImg.objectUrl}
              availableModels={modelKeys.length > 0 ? modelKeys : ['davit_tiny']}
              selectedModel={activeModel}
              onSelectModel={setSelectedModel}
              availableTechniques={allTechs}
              selectedTechnique={activeTech}
              onSelectTechnique={setSelectedTech}
              targetClass={explainedTarget}
              selectedModelPneumoniaScore={activePrediction?.pneumonia_probability ?? null}
            />
          )}
        </div>

        <aside className="lg:col-span-4 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Visual Explanation Guide</h2>
          {activeExplanation && activeTech ? (
            <>
              <p className="font-body text-body-sm text-on-surface-variant">
                {explainedTarget === 'NORMAL'
                  ? 'Colored regions highlight areas of the chest X-ray that supported the NORMAL (non-pneumonia) classification. This is not pneumonia lesion localization.'
                  : 'Colored regions highlight areas of the chest X-ray that influenced the PNEUMONIA assessment. They are not confirmed disease boundaries.'}
              </p>
              <dl className="space-y-xs font-body text-body-sm pt-xs border-t border-outline">
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Overall AI Assessment</dt>
                  <dd className="font-medium text-on-surface">{headlineText}</dd>
                </div>
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Primary Model Score</dt>
                  <dd className="font-medium text-on-surface tabular-nums">
                    {(pneuScore * 100).toFixed(1)}% ({MODEL_DISPLAY[primaryModelId] ?? primaryModelId})
                  </dd>
                </div>
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Normal-Class Score</dt>
                  <dd className="font-medium text-on-surface tabular-nums">{(normScore * 100).toFixed(1)}%</dd>
                </div>
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Model Agreement</dt>
                  <dd className="font-medium text-on-surface">{agreementLabel}</dd>
                </div>
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">RALE-Inspired Extent</dt>
                  <dd className="font-medium text-on-surface">{raleSummary}</dd>
                </div>
                {attentionCoverageSummary && (
                  <div className="flex justify-between gap-xs">
                    <dt className="text-text-muted">Pneumonia Attention Coverage</dt>
                    <dd className="font-medium text-on-surface tabular-nums">{attentionCoverageSummary}</dd>
                  </div>
                )}
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Pneumonia Severity</dt>
                  <dd className="font-medium text-on-surface">{severitySummary}</dd>
                </div>
                <div className="flex justify-between gap-xs pt-xs border-t border-outline">
                  <dt className="text-text-muted">Explanation Model</dt>
                  <dd className="font-medium text-on-surface">{MODEL_DISPLAY[activeModel] ?? activeModel}</dd>
                </div>
                <div className="flex justify-between gap-xs">
                  <dt className="text-text-muted">Method &amp; Target</dt>
                  <dd className="font-medium text-on-surface">
                    {TECH_META[activeTech].label} · {explainedTarget}
                  </dd>
                </div>
                <div>
                  <dt className="text-text-muted">Method Type</dt>
                  <dd className="text-on-surface-variant">{TECH_META[activeTech].methodType}</dd>
                </div>
                {regAttr && regAttr.status === 'success' && (
                  <div className="pt-xs border-t border-outline space-y-micro">
                    <dt className="text-text-muted">Regional AI Attention</dt>
                    <dd className="text-on-surface">
                      <span className="block">
                        Highest focus: <strong>{regAttr.highest_attribution_region}</strong>
                      </span>
                      <span className="block text-xs text-on-surface-variant tabular-nums">
                        Left Lung {((regAttr.left_lung_contribution_fraction ?? 0) * 100).toFixed(1)}% · Right Lung{' '}
                        {((regAttr.right_lung_contribution_fraction ?? 0) * 100).toFixed(1)}% · Inside Lungs{' '}
                        {((regAttr.inside_lung_fraction ?? 0) * 100).toFixed(1)}%
                      </span>
                    </dd>
                  </div>
                )}
              </dl>
            </>
          ) : (
            <p className="font-body text-body-sm text-text-muted">
              No visual explanation was generated for this selection.
            </p>
          )}

          {/* Optional Technical Analysis Details */}
          <details className="pt-sm border-t border-outline group">
            <summary className="font-label text-label-md text-primary cursor-pointer list-none flex items-center justify-between">
              <span>Analysis Details</span>
              <ChevronDown className="w-4 h-4 group-open:rotate-180 transition-transform" aria-hidden="true" />
            </summary>
            <dl className="mt-sm space-y-micro text-xs text-text-muted">
              <div className="flex justify-between">
                <dt>Analysis ID</dt>
                <dd className="font-mono text-on-surface">{job.analysis_id}</dd>
              </div>
              <div className="flex justify-between">
                <dt>Decision Threshold</dt>
                <dd className="tabular-nums text-on-surface">
                  {activePrediction?.applied_threshold?.toFixed(2) ?? '0.50'}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt>Total Duration</dt>
                <dd className="tabular-nums text-on-surface">{result.total_latency_ms.toFixed(0)} ms</dd>
              </div>
              <div className="flex justify-between">
                <dt>Saved Artifacts</dt>
                <dd className="tabular-nums text-on-surface">{artifacts.length}</dd>
              </div>
            </dl>
          </details>
        </aside>
      </section>
    </AppShell>
  );
}
