import { FlaskConical, Loader2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';

interface QuadrantInput {
  extent: number;
  density: number;
}

const QUADRANTS = [
  { key: 'ru', label: 'Right Upper Quadrant' },
  { key: 'rl', label: 'Right Lower Quadrant' },
  { key: 'lu', label: 'Left Upper Quadrant' },
  { key: 'll', label: 'Left Lower Quadrant' },
] as const;

export function ExperimentalSeverityPage() {
  const { analysisId = '' } = useParams();
  const { user } = useAuth();
  const { job, result, isLoading, error } = useAnalysisWithArtifacts(analysisId);
  const storageKey = user?.id && analysisId ? `radilens:rale:${user.id}:${analysisId}` : null;

  const [quadrants, setQuadrants] = useState<Record<string, QuadrantInput>>(() => {
    if (storageKey) {
      try {
        const raw = localStorage.getItem(storageKey);
        if (raw) {
          const parsed = JSON.parse(raw) as { quadrants?: Record<string, QuadrantInput> };
          if (parsed?.quadrants) return parsed.quadrants;
        }
      } catch {
        // Ignore invalid stored RALE state
      }
    }
    return {
      ru: { extent: 0, density: 1 },
      rl: { extent: 0, density: 1 },
      lu: { extent: 0, density: 1 },
      ll: { extent: 0, density: 1 },
    };
  });

  useEffect(() => {
    if (!storageKey) return;
    try {
      localStorage.setItem(
        storageKey,
        JSON.stringify({
          provenance: 'clinician_assessed',
          updated_at: new Date().toISOString(),
          quadrants,
        }),
      );
    } catch {
      // Ignore storage quota issues
    }
  }, [storageKey, quadrants]);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Lung Assessment' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading lung assessment...</span>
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

  const proxy = result.severity?.attribution_proxy ?? null;
  const raleTotal = QUADRANTS.reduce((sum, q) => {
    const val = quadrants[q.key];
    return sum + val.extent * val.density;
  }, 0);

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: job.patient_id ? `Patient ${job.patient_id}` : 'Analysis', to: `/results/${job.analysis_id}` },
        { label: 'Lung Assessment' },
      ]}
    >
      <div>
        <div className="flex flex-wrap items-center gap-xs mb-micro">
          <h1 className="font-headline text-headline-lg text-on-surface">Lung Assessment</h1>
          <StatusBadge tone="warning" label="AI-Assisted · Not Validated" icon={FlaskConical} />
        </div>
        <p className="font-body text-body-sm text-on-surface-variant">
          AI attention coverage and optional clinician-entered RALE scoring. Automated disease severity scoring is not clinically validated.
        </p>
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-md">
        {/* AI Attention Coverage */}
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">AI Attention Coverage</h2>
          {proxy ? (
            <>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {(proxy.attribution_lung_coverage_fraction * 100).toFixed(1)}%
                </span>
                <span className="font-label text-label-md text-text-muted">
                  of segmented lung area highlighted by {proxy.technique}
                </span>
              </div>
              <p className="font-body text-body-sm text-on-surface-variant">
                This measures how much of the anatomical lung region influenced the AI prediction. It is <strong>not</strong> a percentage of lung affected by pneumonia.
              </p>
            </>
          ) : (
            <p className="font-body text-body-sm text-on-surface-variant">
              AI attention coverage is computed during Deep Analysis when both lung segmentation and visual explanations are enabled.
            </p>
          )}
        </article>

        {/* Clinician-Entered RALE Assessment */}
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center justify-between gap-xs">
            <h2 className="font-title text-title-lg text-on-surface">Clinician-Assessed RALE Score</h2>
            <span className="font-headline text-headline-md text-primary tabular-nums">
              {raleTotal} / 48
            </span>
          </div>
          <p className="font-body text-body-sm text-text-muted">
            Optional manual RALE entry (4 quadrants × extent 0–4 × density 1–3). Calculated strictly from clinician-entered values.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
            {QUADRANTS.map((q) => {
              const cur = quadrants[q.key];
              const qScore = cur.extent * cur.density;
              return (
                <div key={q.key} className="p-sm rounded-sm bg-surface border border-outline space-y-xs">
                  <div className="flex justify-between text-body-sm font-medium">
                    <span>{q.label}</span>
                    <span className="tabular-nums text-primary">{qScore} / 12</span>
                  </div>
                  <div className="grid grid-cols-2 gap-xs text-xs">
                    <label className="flex flex-col gap-micro">
                      <span className="text-text-muted">Extent (0–4)</span>
                      <select
                        value={cur.extent}
                        onChange={(e) =>
                          setQuadrants((prev) => ({
                            ...prev,
                            [q.key]: { ...prev[q.key], extent: Number(e.target.value) },
                          }))
                        }
                        className="min-h-8 px-xs rounded-xs border border-outline bg-surface-card"
                      >
                        {[0, 1, 2, 3, 4].map((v) => (
                          <option key={v} value={v}>{v}</option>
                        ))}
                      </select>
                    </label>
                    <label className="flex flex-col gap-micro">
                      <span className="text-text-muted">Density (1–3)</span>
                      <select
                        value={cur.density}
                        onChange={(e) =>
                          setQuadrants((prev) => ({
                            ...prev,
                            [q.key]: { ...prev[q.key], density: Number(e.target.value) },
                          }))
                        }
                        className="min-h-8 px-xs rounded-xs border border-outline bg-surface-card"
                      >
                        {[1, 2, 3].map((v) => (
                          <option key={v} value={v}>{v}</option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>
              );
            })}
          </div>
        </article>
      </div>
    </AppShell>
  );
}
