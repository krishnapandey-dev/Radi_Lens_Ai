import { FlaskConical, Loader2 } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';

export function ExperimentalSeverityPage() {
  const { analysisId = '' } = useParams();
  const { job, result, isLoading, error } = useAnalysisWithArtifacts(analysisId);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Experimental Severity' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading severity/attribution data for {analysisId}...</span>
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

  const severity = result.severity;
  const proxy = severity?.attribution_proxy ?? null;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: job.analysis_id, to: `/results/${job.analysis_id}` },
        { label: 'Experimental Severity' },
      ]}
    >
      <div>
        <div className="flex flex-wrap items-center gap-xs mb-micro">
          <h1 className="font-headline text-headline-lg text-on-surface">Experimental Severity Panel</h1>
          <StatusBadge tone="warning" label="Experimental · Not Validated" icon={FlaskConical} />
        </div>
        <p className="font-body text-body-sm text-on-surface-variant">
          Displays only severity or attribution proxy measurements returned by the backend. Never derived from classifier confidence and never a clinical severity score.
        </p>
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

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
                <span className="font-label text-label-md text-text-muted">of segmented lung mask</span>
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
                  <dt className="text-text-muted">Methodology Verified</dt>
                  <dd className="text-on-surface">{proxy.methodology_verified ? 'Yes' : 'No (Research Proxy)'}</dd>
                </div>
              </dl>
              <p className="font-body text-body-sm text-text-muted">{proxy.disclaimer}</p>
            </>
          ) : (
            <div className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-title text-title-md text-on-surface block mb-micro">
                Proxy Not Computed
              </span>
              <p className="font-body text-body-sm text-on-surface-variant">
                Attribution coverage proxy was not computed for this run (requires non-Quick mode with segmentation and at least one XAI explanation enabled).
              </p>
            </div>
          )}
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col justify-between gap-md">
          <div className="space-y-sm">
            <h2 className="font-title text-title-lg text-on-surface">Validated Clinical Severity</h2>
            <div className="flex items-center justify-between p-sm rounded-sm bg-surface border border-outline">
              <span className="font-body text-body-sm text-text-muted">Status</span>
              <StatusBadge
                tone={severity?.status === 'success' ? 'warning' : 'neutral'}
                label={severity?.status ? severity.status.toUpperCase() : 'UNAVAILABLE'}
              />
            </div>
            <dl className="space-y-xs font-body text-body-sm">
              <div className="flex justify-between">
                <dt className="text-text-muted">Affected Lung %</dt>
                <dd className="text-on-surface">
                  {severity?.affected_lung_percentage !== null &&
                  severity?.affected_lung_percentage !== undefined
                    ? `${severity.affected_lung_percentage.toFixed(1)}%`
                    : 'Unavailable (no validated lesion mask)'}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-text-muted">RALE-Inspired Score</dt>
                <dd className="text-on-surface">
                  {severity?.rale_inspired_score_out_of_16 !== null &&
                  severity?.rale_inspired_score_out_of_16 !== undefined
                    ? `${severity.rale_inspired_score_out_of_16} / 16`
                    : 'Unavailable'}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-text-muted">Severity Category</dt>
                <dd className="text-on-surface">{severity?.severity_category ?? 'Unavailable'}</dd>
              </div>
            </dl>
            {severity?.limitations && severity.limitations.length > 0 && (
              <ul className="list-disc pl-md text-xs text-text-muted space-y-micro pt-xs border-t border-outline">
                {severity.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            )}
          </div>
        </article>
      </div>
    </AppShell>
  );
}
