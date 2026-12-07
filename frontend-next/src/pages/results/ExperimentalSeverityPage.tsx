import { AlertTriangle, Info, Loader2 } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';

const MODEL_DISPLAY: Record<string, string> = {
  davit_tiny: 'DaViT-Tiny',
  densenet121: 'DenseNet121',
  resnet18: 'ResNet18',
  vgg16: 'VGG16',
};

export function ExperimentalSeverityPage() {
  const { analysisId = '' } = useParams();
  const { job, result, isLoading, error } = useAnalysisWithArtifacts(analysisId);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Severity' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading severity and regional lung summary...</span>
        </div>
      </AppShell>
    );
  }

  if (!job || !result || error?.status === 404) {
    return (
      <RecordNotFoundState
        recordType="Analysis"
        recordId={analysisId || 'Unknown'}
        backTo="/history"
        backLabel="Return to Analysis History"
      />
    );
  }

  const sev = result.severity;
  const proxy = sev?.attribution_proxy ?? null;
  const primaryMid = Object.prototype.hasOwnProperty.call(result.predictions, 'davit_tiny')
    ? 'davit_tiny'
    : Object.keys(result.predictions)[0];

  const primaryRegExp =
    result.explanations.find(
      (e) => e.model_id === primaryMid && e.regional_attribution?.status === 'success',
    ) ??
    result.explanations.find((e) => e.regional_attribution?.status === 'success') ??
    null;
  const reg = primaryRegExp?.regional_attribution ?? null;

  const hasRale =
    sev?.rale_inspired_score_out_of_16 !== null &&
    sev?.rale_inspired_score_out_of_16 !== undefined;
  const hasSeverity =
    Boolean(sev?.severity_category) && sev?.severity_category !== 'UNAVAILABLE_EXPERIMENTAL';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: job.patient_id ? `Patient ${job.patient_id}` : 'Analysis', to: `/results/${job.analysis_id}` },
        { label: 'Severity' },
      ]}
    >
      <div>
        <div className="flex flex-wrap items-center gap-xs mb-micro">
          <h1 className="font-headline text-headline-lg text-on-surface">Severity</h1>
          <StatusBadge tone="neutral" label="Read-Only Summary" icon={Info} />
        </div>
        <p className="font-body text-body-sm text-on-surface-variant">
          Summary of available RALE/severity measurements and regional AI attention distribution across anatomical lung fields.
        </p>
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

      {/* Top Read-Only Severity & RALE Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">Overall RALE Score</span>
          {hasRale ? (
            <>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">
                {sev?.rale_inspired_score_out_of_16?.toFixed(1)} / 16 (RALE-Inspired)
              </span>
              <p className="font-body text-body-sm text-on-surface-variant">
                Experimental extent estimate derived from supplied region measurements; not original clinical RALE (0–48).
              </p>
            </>
          ) : (
            <>
              <span className="font-headline text-headline-md text-on-surface">Unavailable</span>
              <p className="font-body text-body-sm text-on-surface-variant">
                Original RALE scoring (0–48) requires measured quadrant opacity extent and density scores, which are not automatically generated from X-ray pixels or AI confidence.
              </p>
            </>
          )}
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">Pneumonia Severity Assessment</span>
          {hasSeverity ? (
            <span className="font-headline text-headline-md text-on-surface">
              {sev?.severity_category}
            </span>
          ) : (
            <>
              <span className="font-headline text-headline-md text-on-surface">Unavailable</span>
              <p className="font-body text-body-sm text-on-surface-variant">
                Automated pneumonia-specific severity grading is not supported or clinically validated by the current classification models.
              </p>
            </>
          )}
        </article>
      </div>

      {/* Regional AI Attention Contribution */}
      <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
        <div className="flex flex-wrap items-center justify-between gap-xs">
          <div>
            <h2 className="font-title text-title-lg text-on-surface">
              Regional Lung AI Attention Contribution
            </h2>
            <p className="font-body text-body-sm text-text-muted">
              {reg
                ? `Computed from numerical ${reg.technique.toUpperCase()} attributions (${MODEL_DISPLAY[reg.model_id] ?? reg.model_id}, target: ${reg.explained_target_class}) inside anatomical lung masks.`
                : 'Regional AI attention distribution requires both valid lung segmentation and a completed visual explanation.'}
            </p>
          </div>
          {reg?.highest_attribution_region && (
            <StatusBadge
              tone="warning"
              label={`Highest Focus: ${reg.highest_attribution_region}`}
              icon={AlertTriangle}
            />
          )}
        </div>

        {reg && reg.status === 'success' ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg items-center">
            {/* Visual Left / Right & Quadrant Lung Diagram */}
            <div className="lg:col-span-5 bg-viewer-canvas rounded-md p-md border border-outline-strong flex flex-col items-center gap-xs">
              <div className="grid grid-cols-2 gap-xs w-full max-w-xs text-center text-xs">
                {[
                  { label: 'Right Upper', val: reg.right_upper_contribution_fraction ?? 0 },
                  { label: 'Left Upper', val: reg.left_upper_contribution_fraction ?? 0 },
                  { label: 'Right Lower', val: reg.right_lower_contribution_fraction ?? 0 },
                  { label: 'Left Lower', val: reg.left_lower_contribution_fraction ?? 0 },
                ].map((q) => {
                  const pct = q.val * 100;
                  const opacity = Math.min(0.85, Math.max(0.18, q.val * 1.8));
                  return (
                    <div
                      key={q.label}
                      className="rounded-sm p-md border border-outline-strong/40 flex flex-col items-center justify-center"
                      style={{ backgroundColor: `rgba(3, 105, 161, ${opacity.toFixed(2)})` }}
                    >
                      <span className="font-label text-label-md text-on-viewer-canvas">{q.label}</span>
                      <span className="font-headline text-title-lg text-on-viewer-canvas tabular-nums">
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                  );
                })}
              </div>
              <span className="font-body text-xs text-outline-strong">
                Radiological view (patient right on left · patient left on right)
              </span>
            </div>

            {/* Percentage Bars */}
            <div className="lg:col-span-7 space-y-sm">
              {[
                { label: 'Left Lung Contribution', val: reg.left_lung_contribution_fraction ?? 0, tone: 'bg-primary' },
                { label: 'Right Lung Contribution', val: reg.right_lung_contribution_fraction ?? 0, tone: 'bg-primary' },
                { label: 'Inside Combined Lung Mask', val: reg.inside_lung_fraction ?? 0, tone: 'bg-success' },
                { label: 'Outside Combined Lung Mask', val: reg.outside_lung_fraction ?? 0, tone: 'bg-warning' },
              ].map((bar) => (
                <div key={bar.label}>
                  <div className="flex justify-between text-body-sm mb-micro">
                    <span className="font-medium text-on-surface">{bar.label}</span>
                    <span className="font-semibold tabular-nums">{(bar.val * 100).toFixed(1)}%</span>
                  </div>
                  <div className="w-full h-2.5 bg-surface-muted rounded-full overflow-hidden">
                    <div
                      className={`h-full ${bar.tone} rounded-full`}
                      style={{ width: `${Math.min(100, Math.round(bar.val * 100))}%` }}
                    />
                  </div>
                </div>
              ))}

              {proxy && (
                <p className="font-body text-body-sm text-on-surface-variant pt-xs border-t border-outline">
                  Combined AI attention coverage above threshold ({(proxy.threshold * 100).toFixed(0)}%):{' '}
                  <strong className="tabular-nums">
                    {(proxy.attribution_lung_coverage_fraction * 100).toFixed(1)}%
                  </strong>{' '}
                  of segmented lung area.
                </p>
              )}

              <p className="font-body text-xs text-text-muted">
                {reg.disclaimer}
              </p>
            </div>
          </div>
        ) : (
          <p className="font-body text-body-sm text-on-surface-variant">
            {reg?.unavailable_reason ??
              'Regional AI attention contribution is unavailable for this analysis.'}
          </p>
        )}
      </article>
    </AppShell>
  );
}
