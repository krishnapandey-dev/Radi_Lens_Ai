import { CheckCircle2, FileText, Info, Plus, AlertTriangle, XCircle } from 'lucide-react';
import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { XaiViewport } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import type { ModelId, XAITechnique } from '../../types/radiology';

export function ResultsExplainabilityPage() {
  const { analysisId = '' } = useParams();
  const { analyses } = useStudio();
  const analysis = analysisId ? analyses[analysisId] : undefined;

  const modelKeys = (analysis ? Object.keys(analysis.predictions) : []) as ModelId[];
  const [selectedModel, setSelectedModel] = useState<ModelId>(modelKeys[0] ?? 'densenet121');
  const activeModel = modelKeys.includes(selectedModel) ? selectedModel : modelKeys[0] ?? 'densenet121';

  const modelExplanations = analysis
    ? analysis.explanations.filter((e) => e.model_id === activeModel)
    : [];
  const allTechs = Array.from(
    new Set(
      (modelExplanations.length > 0 ? modelExplanations : analysis?.explanations ?? []).map(
        (e) => e.technique,
      ),
    ),
  ) as XAITechnique[];

  const [selectedTech, setSelectedTech] = useState<XAITechnique>(allTechs[0] ?? 'gradcam');
  const activeTech: XAITechnique | null =
    allTechs.length === 0 ? null : allTechs.includes(selectedTech) ? selectedTech : allTechs[0];

  if (!analysis) {
    return (
      <RecordNotFoundState
        recordType="Analysis"
        recordId={analysisId || 'Unknown'}
        backTo="/history"
        backLabel="Return to Analysis History"
      />
    );
  }

  const activePrediction = analysis.predictions[activeModel];
  const activeExplanation =
    analysis.explanations.find((e) => e.model_id === activeModel && e.technique === activeTech) ??
    analysis.explanations.find((e) => e.technique === activeTech) ??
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
        { label: analysis.request_id },
      ]}
    >
      {/* Results Header */}
      <div className="bg-surface-card border border-outline rounded-md p-md lg:p-lg shadow-sm flex flex-col lg:flex-row lg:items-center justify-between gap-md">
        <div className="flex flex-col gap-micro">
          <div className="flex flex-wrap items-center gap-xs">
            <h1 className="font-headline text-headline-md text-on-surface font-mono">{analysis.request_id}</h1>
            <StatusBadge
              tone={
                analysis.status === 'success'
                  ? 'success'
                  : analysis.status === 'partial_success'
                    ? 'warning'
                    : 'error'
              }
              label={
                analysis.status === 'success'
                  ? 'Completed'
                  : analysis.status === 'partial_success'
                    ? 'Partial Success'
                    : 'Failed'
              }
              icon={
                analysis.status === 'success'
                  ? CheckCircle2
                  : analysis.status === 'partial_success'
                    ? AlertTriangle
                    : XCircle
              }
            />
            <span className="font-mono text-mono-sm text-on-surface-variant bg-surface-muted px-xs py-micro rounded-xs">
              {analysis.patient_id ? `Patient: ${analysis.patient_id}` : 'Standalone'}
            </span>
            <StatusBadge tone="warning" label={analysis.demo_label} icon={Info} />
          </div>
          <p className="font-body text-body-sm text-text-muted tabular-nums">
            {analysis.timestamp_utc.slice(0, 16).replace('T', ' ')} UTC ·{' '}
            <span className="capitalize">{analysis.mode}</span> Mode · Total latency:{' '}
            {analysis.total_latency_ms.toLocaleString()} ms · Unvalidated research output
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-xs">
          <Link
            to={`/reports/RPT-${analysis.request_id}/preview`}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-md hover:bg-surface-muted"
          >
            <FileText className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>Export Report</span>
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
      {analysis.status === 'partial_success' && (
        <div className="p-md rounded-sm bg-warning-container/70 border border-warning/30 flex items-start gap-xs" role="status">
          <AlertTriangle className="w-5 h-5 text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
          <div className="font-body text-body-sm text-on-warning-container">
            <span className="font-semibold">Partial Success:</span> Classifier predictions completed, while one or more auxiliary stages reported warnings ({analysis.warnings.join(' ')}).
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
            {activePrediction?.applied_threshold?.toFixed(2) ?? '0.50'} (default)
          </span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-sm">
          <span className="font-label text-label-md text-text-muted block">Inference Latency</span>
          <span className="font-body text-body-sm text-on-surface tabular-nums">
            {activePrediction?.latency_ms ?? 0} ms · {activePrediction?.model_version ?? 'demo'}
          </span>
        </div>
      </section>

      <ResultsSubNav analysisId={analysis.request_id} />

      {/* Explainability Workspace */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
        <div className="lg:col-span-8">
          <XaiViewport
            imagePreviewUrl={analysis.image_preview_url}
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
                  <dd className="tabular-nums text-on-surface">{activeExplanation.execution_time_ms ?? 0} ms</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Preprocessing</dt>
                  <dd className="text-on-surface">{activeExplanation.preprocessing_provenance ?? '224×224'}</dd>
                </div>
                <div className="flex justify-between gap-xs pb-xs border-b border-outline">
                  <dt className="text-text-muted">Observed Coverage</dt>
                  <dd className="tabular-nums text-on-surface">
                    {activeExplanation.observed_region_coverage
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
              </dl>

              <div className="p-sm rounded-sm bg-surface border border-outline">
                <span className="font-label text-label-md text-on-surface block mb-micro">
                  Scientific Limitations
                </span>
                <p className="font-body text-body-sm text-on-surface-variant">
                  {activeExplanation.scientific_limitations[0] ??
                    'Spatial heatmaps reflect gradient or perturbation sensitivity and can highlight non-pathological correlations.'}
                </p>
              </div>
            </>
          ) : (
            <p className="font-body text-body-sm text-text-muted">
              No explanation artifact was requested in this run.
            </p>
          )}
        </aside>
      </section>
    </AppShell>
  );
}
