import { ArrowRight, Clock, Info, Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ChestRadiographGraphic } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useStudio } from '../../context/StudioContext';
import { buildSimulatedAnalysisResponse, validateAnalysisRequest } from '../../services/analysisService';

const PIPELINE_STAGES = [
  '1. Upload & input validation',
  '2. Suitability screening',
  '3. Lung segmentation',
  '4. Multi-model classification',
  '5. Explainability generation',
  '6. Experimental severity proxy',
  '7. Artifact saving',
  '8. Results ready',
];

export function StudioReviewPage() {
  const navigate = useNavigate();
  const {
    upload,
    linkageMode,
    selectedPatientId,
    newPatientAlias,
    config,
    saveAnalysisRun,
  } = useStudio();

  const [stepView, setStepView] = useState<'review' | 'processing'>('review');
  const [simulatePartial, setSimulatePartial] = useState(false);
  const [completedStageIndex, setCompletedStageIndex] = useState(-1);
  const [latestRunId, setLatestRunId] = useState<string>('ANL-2026-0842');

  const validation = validateAnalysisRequest(config);
  const patientScope =
    linkageMode === 'standalone'
      ? 'Standalone (no patient linked)'
      : linkageMode === 'existing'
        ? selectedPatientId
        : `${newPatientAlias} (new demo ID)`;

  useEffect(() => {
    if (stepView !== 'processing') return;
    if (completedStageIndex >= PIPELINE_STAGES.length - 1) return;

    const timer = window.setTimeout(() => {
      setCompletedStageIndex((idx) => idx + 1);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [stepView, completedStageIndex]);

  const handleRunSimulated = () => {
    const res = buildSimulatedAnalysisResponse({
      request: config,
      patientId:
        linkageMode === 'standalone'
          ? null
          : linkageMode === 'existing'
            ? selectedPatientId
            : newPatientAlias,
      imageMeta: {
        width: upload.width || 2048,
        height: upload.height || 2048,
        sizeBytes: upload.sizeBytes || 5_054_464,
        format: upload.format === 'JPEG' ? 'JPEG' : 'PNG',
        previewUrl: upload.previewUrl ?? undefined,
      },
      simulatePartialSuccess: simulatePartial,
    });
    saveAnalysisRun(res);
    setLatestRunId(res.request_id);
    setCompletedStageIndex(0);
    setStepView('processing');
  };

  const isFinished = stepView === 'processing' && completedStageIndex >= PIPELINE_STAGES.length - 1;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'AI Diagnostic Studio', to: '/studio/upload' },
        { label: 'Review & Processing' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
          <div>
            <h1 className="font-headline text-headline-lg text-on-surface">Review &amp; Pipeline Execution</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Step 3 &amp; 4: Confirm configuration parameters and monitor simulated frontend pipeline progress.
            </p>
          </div>
          <div className="inline-flex rounded-sm border border-outline bg-surface-card p-micro self-start" role="tablist" aria-label="Step view">
            <button
              type="button"
              role="tab"
              aria-selected={stepView === 'review'}
              onClick={() => setStepView('review')}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                stepView === 'review'
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Step 3: Review
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={stepView === 'processing'}
              onClick={() => setStepView('processing')}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                stepView === 'processing'
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Step 4: Processing
            </button>
          </div>
        </div>
        <StudioStepper currentStep={3} />
      </div>

      {stepView === 'review' ? (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-lg">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-lg items-start">
            <div className="md:col-span-4 flex flex-col gap-xs">
              <div className="aspect-square rounded-sm bg-viewer-canvas border border-outline overflow-hidden">
                {upload.previewUrl ? (
                  <img
                    src={upload.previewUrl}
                    alt={upload.fileName}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <ChestRadiographGraphic />
                )}
              </div>
              <span className="font-mono text-mono-sm text-text-muted truncate">
                {upload.fileName || 'cxr_frontal_pa_demo.png'} · {patientScope}
              </span>
            </div>

            <div className="md:col-span-8 grid grid-cols-1 sm:grid-cols-2 gap-sm">
              <div className="p-sm rounded-sm bg-surface border border-outline">
                <span className="font-label text-label-md text-text-muted block">Analysis Mode</span>
                <span className="font-title text-title-md text-on-surface capitalize">{config.mode} Analysis</span>
              </div>
              <div className="p-sm rounded-sm bg-surface border border-outline">
                <span className="font-label text-label-md text-text-muted block">Workload Validation</span>
                <span
                  className={`font-mono text-mono-sm tabular-nums ${
                    validation.valid ? 'text-on-success-container' : 'text-error'
                  }`}
                >
                  {validation.combinationCount} / 4 combinations
                </span>
              </div>
              <div className="p-sm rounded-sm bg-surface border border-outline sm:col-span-2">
                <span className="font-label text-label-md text-text-muted block">Selected Models &amp; XAI</span>
                <span className="font-mono text-mono-sm text-on-surface">
                  {validation.selectedModels.join(', ')} ×{' '}
                  {config.explanations.length > 0 ? config.explanations.join(', ') : 'none'}
                </span>
              </div>
              <div className="p-sm rounded-sm bg-surface border border-outline sm:col-span-2">
                <span className="font-label text-label-md text-text-muted block">Segmentation &amp; Artifacts</span>
                <span className="font-body text-body-sm text-on-surface">
                  {config.run_segmentation ? 'Lung segmentation enabled' : 'Segmentation disabled'} ·{' '}
                  {config.use_lung_focused_input ? 'Lung-focused input' : 'Original input'} ·{' '}
                  {config.save_artifacts ? 'Save artifacts' : 'No artifact persistence'} ·{' '}
                  {config.compute_attribution_proxy
                    ? `Experimental coverage proxy (threshold ${config.attribution_proxy_threshold.toFixed(2)})`
                    : 'Coverage proxy disabled'}
                </span>
              </div>
            </div>
          </div>

          <label className="flex items-center gap-xs cursor-pointer">
            <input
              type="checkbox"
              checked={simulatePartial}
              onChange={(e) => setSimulatePartial(e.target.checked)}
              className="rounded-xs border-outline-strong text-primary focus:ring-primary"
            />
            <span className="font-body text-body-sm text-on-surface-variant">
              Simulate partial-success state (degraded segmentation mask) for UI verification
            </span>
          </label>

          <div className="p-sm rounded-sm bg-warning-container/60 border border-warning/30 flex items-start gap-xs">
            <Info className="w-[18px] h-[18px] text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
            <p className="font-body text-body-sm text-on-warning-container">
              Research Use Only (Simulated Demonstration): Outputs generated in this frontend preview are illustrative demonstration data, not real model inference or clinical diagnoses.
            </p>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-sm pt-sm border-t border-outline">
            <Link
              to="/studio/configure"
              className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
            >
              Edit Configuration
            </Link>
            <button
              type="button"
              disabled={!validation.valid || upload.validationError !== null}
              onClick={handleRunSimulated}
              className="inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Play className="w-[18px] h-[18px]" aria-hidden="true" />
              <span>Run Simulated Analysis</span>
            </button>
          </div>
        </section>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-lg">
          <div className="flex flex-wrap items-center justify-between gap-sm">
            <div>
              <div className="flex items-center gap-xs">
                <h2 className="font-title text-title-lg text-on-surface">Simulated Analysis Pipeline</h2>
                <span className="font-mono text-mono-sm text-text-muted">{latestRunId}</span>
              </div>
              <p className="font-body text-body-sm text-on-surface-variant">
                Indeterminate execution indicator (demonstration mode)—no fabricated completion percentages or time estimates.
              </p>
            </div>
            <StatusBadge
              tone={isFinished ? (simulatePartial ? 'warning' : 'success') : 'warning'}
              label={
                isFinished
                  ? simulatePartial
                    ? 'Partial Success (Demo)'
                    : 'Completed (Demo)'
                  : 'Running (Simulated)'
              }
              icon={Clock}
            />
          </div>

          <div className="w-full h-2 bg-surface-muted rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-surface-enter ${
                isFinished ? 'bg-success w-full' : 'bg-primary w-2/5'
              }`}
            />
          </div>

          <ol className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
            {PIPELINE_STAGES.map((stage, idx) => {
              const done = idx <= completedStageIndex;
              const running = idx === completedStageIndex + 1 && !isFinished;
              return (
                <li
                  key={stage}
                  className={`p-sm rounded-sm border flex items-center justify-between ${
                    running
                      ? 'bg-primary-container/30 border-primary/40'
                      : 'bg-surface border-outline'
                  }`}
                >
                  <span
                    className={`font-label text-label-md ${
                      done || running ? 'text-on-surface' : 'text-text-muted'
                    }`}
                  >
                    {stage}
                  </span>
                  <span
                    className={`font-label text-label-md ${
                      done
                        ? 'text-on-success-container'
                        : running
                          ? 'text-primary'
                          : 'text-text-muted'
                    }`}
                  >
                    {done ? 'Completed' : running ? 'Running' : 'Queued'}
                  </span>
                </li>
              );
            })}
          </ol>

          <div className="flex flex-wrap items-center justify-between gap-sm pt-sm border-t border-outline">
            <Link
              to="/dashboard"
              className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
            >
              Leave &amp; Return via Dashboard
            </Link>
            <button
              type="button"
              onClick={() => navigate(`/results/${latestRunId}`)}
              className="inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
            >
              <span>View Completed Results</span>
              <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
            </button>
          </div>
        </section>
      )}
    </AppShell>
  );
}
