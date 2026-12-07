import { AlertTriangle, ChevronDown, Info, Loader2 } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';

const MODEL_DISPLAY: Record<string, string> = {
  davit_tiny: 'DaViT-Tiny',
  densenet121: 'DenseNet121',
  resnet18: 'ResNet18',
  vgg16: 'VGG16',
};

export function ExperimentalSeverityPage() {
  const { analysisId = '' } = useParams();
  const { job, result, isLoading, error } = useAnalysisWithArtifacts(analysisId);
  const { getPatientDisplay } = usePatientNameMap();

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
  const raleExt = sev?.rale_inspired_extent ?? null;
  const hasExtentScore =
    raleExt?.status === 'success' &&
    raleExt.total_extent_score !== null &&
    raleExt.total_extent_score !== undefined;
  const hasLegacyRale =
    !raleExt &&
    sev?.rale_inspired_score_out_of_16 !== null &&
    sev?.rale_inspired_score_out_of_16 !== undefined;
  const hasClinicalSeverity =
    Boolean(sev?.severity_category) && sev?.severity_category !== 'UNAVAILABLE_EXPERIMENTAL';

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

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: job.patient_id ? getPatientDisplay(job.patient_id) : 'Analysis', to: `/results/${job.analysis_id}` },
        { label: 'Severity' },
      ]}
    >
      <div>
        <div className="flex flex-wrap items-center gap-xs mb-micro">
          <h1 className="font-headline text-headline-lg text-on-surface">Severity</h1>
          <StatusBadge tone="warning" label="Experimental AI-Derived Extent" icon={Info} />
        </div>
        <p className="font-body text-body-sm text-on-surface-variant">
          Experimental AI-derived assessment, not a validated clinical severity score. Please consult a medical professional.
        </p>
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

      {raleExt?.model_disagreement_present && raleExt.status === 'success' && (
        <div className="p-md rounded-sm bg-warning-container/60 border border-warning/30 flex items-start gap-xs" role="status">
          <AlertTriangle className="w-5 h-5 text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
          <p className="font-body text-body-sm text-on-warning-container">
            Models disagreed on this X-ray. The attention extent measurement reflects the selected primary model (
            <strong>{MODEL_DISPLAY[raleExt.source_classifier ?? ''] ?? raleExt.source_classifier}</strong>) rather than clinical consensus.
          </p>
        </div>
      )}

      {/* Top Read-Only Extent & Severity Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">
            RALE-Inspired Attention Extent
          </span>
          {hasExtentScore ? (
            <>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">
                {raleExt.total_extent_score} / {raleExt.max_extent_score}
              </span>
              <p className="font-body text-xs text-on-surface-variant">
                Experimental 0–16 attribution extent score (distinct from original clinical RALE 0–48).
              </p>
            </>
          ) : hasLegacyRale ? (
            <>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">
                {sev?.rale_inspired_score_out_of_16?.toFixed(1)} / 16
              </span>
              <p className="font-body text-xs text-on-surface-variant">
                RALE-inspired extent measurement.
              </p>
            </>
          ) : (
            <>
              <span className="font-headline text-headline-md text-on-surface">Unavailable</span>
              <p className="font-body text-xs text-on-surface-variant">
                {raleExt?.unavailable_reason ?? 'Requires valid lung segmentation and pneumonia-target Grad-CAM.'}
              </p>
            </>
          )}
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">AI Attention Extent Level</span>
          <span className="font-headline text-headline-md text-on-surface">
            {hasExtentScore ? raleExt.attention_extent_level : 'Unavailable'}
          </span>
          <p className="font-body text-xs text-on-surface-variant">
            Descriptive experimental band based on overall in-lung attention coverage.
          </p>
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">
            Pneumonia Attention Coverage
          </span>
          <span className="font-headline text-headline-md text-on-surface tabular-nums">
            {hasExtentScore && raleExt.overall_attention_coverage_percentage !== null
              ? `${raleExt.overall_attention_coverage_percentage.toFixed(1)}%`
              : 'Unavailable'}
          </span>
          <p className="font-body text-xs text-on-surface-variant">
            Share of segmented lung pixels highlighted by pneumonia-target Grad-CAM (not confirmed affected lung area).
          </p>
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
          <span className="font-label text-label-md text-text-muted">Clinical Pneumonia Severity</span>
          <span className="font-headline text-headline-md text-on-surface">
            {hasClinicalSeverity ? sev?.severity_category : 'Unavailable'}
          </span>
          <p className="font-body text-xs text-on-surface-variant">
            {hasClinicalSeverity
              ? 'Independently supplied severity assessment.'
              : 'Clinical severity grading is not validated or supported without independent clinical measurements.'}
          </p>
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

              <p className="font-body text-xs text-text-muted pt-xs border-t border-outline">
                {reg.disclaimer}
              </p>
            </div>
          </div>
        ) : (
          <p className="font-body text-body-sm text-on-surface-variant">
            {reg?.unavailable_reason ?? 'Regional AI attention contribution is unavailable for this analysis.'}
          </p>
        )}

        {/* Optional Technical Details for Regional Extent Calculations */}
        {raleExt && (
          <details className="pt-sm border-t border-outline group">
            <summary className="font-label text-label-md text-primary cursor-pointer list-none flex items-center justify-between">
              <span>Regional Extent Technical Details</span>
              <ChevronDown className="w-4 h-4 group-open:rotate-180 transition-transform" aria-hidden="true" />
            </summary>
            <div className="mt-sm space-y-sm text-xs text-on-surface-variant">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-xs">
                <div>
                  <span className="text-text-muted block">Source Classifier</span>
                  <span className="font-medium text-on-surface">
                    {MODEL_DISPLAY[raleExt.source_classifier ?? ''] ?? raleExt.source_classifier ?? '—'}
                  </span>
                </div>
                <div>
                  <span className="text-text-muted block">Target Class &amp; Method</span>
                  <span className="font-medium text-on-surface">
                    {raleExt.target_class} · {raleExt.technique.toUpperCase()}
                  </span>
                </div>
                <div>
                  <span className="text-text-muted block">Attribution Threshold</span>
                  <span className="font-medium text-on-surface tabular-nums">
                    {raleExt.attribution_threshold.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-text-muted block">Methodology Version</span>
                  <span className="font-mono text-on-surface">{raleExt.methodology_version}</span>
                </div>
              </div>

              {raleExt.regional_scores.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-outline text-text-muted">
                        <th className="py-xs pr-md">Anatomical Region</th>
                        <th className="py-xs pr-md">Highlighted / Total Pixels</th>
                        <th className="py-xs pr-md">Attention Coverage</th>
                        <th className="py-xs">Extent Points (0–4)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-outline">
                      {raleExt.regional_scores.map((r) => (
                        <tr key={r.region_name}>
                          <td className="py-xs pr-md font-medium text-on-surface">{r.region_name}</td>
                          <td className="py-xs pr-md tabular-nums">
                            {r.highlighted_pixels.toLocaleString()} / {r.total_pixels.toLocaleString()}
                          </td>
                          <td className="py-xs pr-md tabular-nums">
                            {r.attention_coverage_percentage.toFixed(2)}%
                          </td>
                          <td className="py-xs font-semibold tabular-nums">{r.extent_score} / 4</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <p className="text-text-muted">{raleExt.reference_citation}</p>
            </div>
          </details>
        )}
      </article>
    </AppShell>
  );
}
