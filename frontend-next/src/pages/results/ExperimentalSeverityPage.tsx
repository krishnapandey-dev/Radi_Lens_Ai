import { FlaskConical } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

export function ExperimentalSeverityPage() {
  const { analysisId = '' } = useParams();
  const { analyses } = useStudio();
  const analysis = analysisId ? analyses[analysisId] : undefined;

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
  const proxy = analysis.severity?.attribution_proxy ?? null;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: analysis.request_id, to: `/results/${analysis.request_id}` },
        { label: 'Experimental Severity' },
      ]}
    >
      <div>
        <div className="flex flex-wrap items-center gap-xs mb-micro">
          <h1 className="font-headline text-headline-lg text-on-surface">Experimental Severity Panel</h1>
          <StatusBadge tone="warning" label="Experimental · Not Validated" icon={FlaskConical} />
        </div>
        <p className="font-body text-body-sm text-on-surface-variant">
          Attribution lung coverage proxy for research exploration. Never derived from classifier confidence and never a clinical severity score.
        </p>
      </div>

      <ResultsSubNav analysisId={analysis.request_id} />

      <div className="p-md rounded-md bg-warning-container/60 border border-warning/30 flex items-start gap-sm" role="note">
        <FlaskConical className="w-5 h-5 text-on-warning-container mt-micro shrink-0" aria-hidden="true" />
        <div className="font-body text-body-sm text-on-warning-container">
          <span className="font-semibold block">Scientific Limitation Notice</span>
          The attribution coverage proxy measures the fraction of segmented lung pixels exceeding the attribution threshold. It is <strong>not</strong> affected-lung percentage, disease extent, or a clinical RALE score.
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Attribution Lung Coverage Proxy</h2>
          {proxy ? (
            <>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {(proxy.attribution_lung_coverage_fraction * 100).toFixed(1)}%
                </span>
                <span className="font-label text-label-md text-text-muted">of segmented lung mask (Demo)</span>
              </div>
              <dl className="space-y-xs font-body text-body-sm pt-sm border-t border-outline">
                <div className="flex justify-between">
                  <dt className="text-text-muted">Source Model</dt>
                  <dd className="font-mono text-mono-sm text-on-surface">{proxy.model_id}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-text-muted">XAI Technique</dt>
                  <dd className="font-mono text-mono-sm text-on-surface">{proxy.technique}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-text-muted">Attribution Threshold</dt>
                  <dd className="tabular-nums text-on-surface">{proxy.threshold.toFixed(2)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-text-muted">Normalization Method</dt>
                  <dd className="text-on-surface">{proxy.normalization}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-text-muted">Candidate-Region Provenance</dt>
                  <dd className="text-on-surface">Not supplied</dd>
                </div>
              </dl>
            </>
          ) : (
            <div className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-title text-title-md text-on-surface block mb-micro">
                Proxy Not Computed
              </span>
              <p className="font-body text-body-sm text-on-surface-variant">
                Attribution coverage proxy requires a non-Quick mode with both lung segmentation and at least one compatible XAI explanation enabled.
              </p>
            </div>
          )}
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col justify-between gap-md">
          <div className="flex flex-col gap-xs">
            <div className="flex items-center justify-between">
              <h2 className="font-title text-title-lg text-on-surface">Clinical Severity &amp; RALE Scoring</h2>
              <span className="px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant font-label text-label-md">
                Not Validated
              </span>
            </div>
            <p className="font-body text-body-sm text-on-surface-variant">
              Clinical severity categories (mild, moderate, severe, critical) and RALE scoring are <strong>Unavailable / Not Validated</strong> in this research pipeline.
            </p>
          </div>
          <div className="p-md rounded-sm bg-surface border border-outline">
            <span className="font-label text-label-md text-text-muted block">
              Experimental Affected-Lung Percentage
            </span>
            <span className="font-title text-title-md text-on-surface">
              Unavailable (requires validated candidate-region mask)
            </span>
          </div>
        </article>
      </div>
    </AppShell>
  );
}
