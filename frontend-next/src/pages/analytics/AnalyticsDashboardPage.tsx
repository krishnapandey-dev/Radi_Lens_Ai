import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, BarChart3, Clock, Cpu, Loader2, Sparkles } from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { useAuth } from '../../context/AuthContext';
import { fetchAnalytics } from '../../services/apiClient';

export function AnalyticsDashboardPage() {
  const { user } = useAuth();

  const analyticsQuery = useQuery({
    queryKey: ['analytics', user?.id],
    queryFn: ({ signal }) => fetchAnalytics(signal),
    enabled: Boolean(user?.id),
  });

  const data = analyticsQuery.data;

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Analytics' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            Operational Analytics
          </h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Execution telemetry computed strictly from persisted backend analyses.
          </p>
        </div>
      </div>

      {analyticsQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading research analytics...</span>
        </div>
      ) : analyticsQuery.isError ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container flex items-center justify-between">
          <span>Failed to load operational analytics.</span>
          <button
            type="button"
            onClick={() => void analyticsQuery.refetch()}
            className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
          >
            Retry
          </button>
        </div>
      ) : !data || data.empty ? (
        <section className="bg-surface-card border border-outline rounded-md p-2xl text-center space-y-sm shadow-sm">
          <BarChart3 className="w-10 h-10 text-primary mx-auto" aria-hidden="true" />
          <h2 className="font-title text-title-lg text-on-surface">Insufficient Data for Analytics</h2>
          <p className="font-body text-body-sm text-on-surface-variant max-w-md mx-auto">
            Run one or more radiograph analyses in the AI Studio to populate latency, model agreement, and XAI completion telemetry.
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Go to AI Studio
          </Link>
        </section>
      ) : (
        <>
          <div className="p-md rounded-md bg-warning-container/60 border border-warning/30 flex items-start gap-sm" role="note">
            <AlertTriangle className="w-5 h-5 text-on-warning-container mt-0.5 shrink-0" aria-hidden="true" />
            <p className="font-body text-body-sm text-on-warning-container">
              {data.evaluation_metrics_notice}
            </p>
          </div>

          <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <div className="flex items-center justify-between text-text-muted mb-micro">
                <span className="font-label text-label-md">Total Analyses</span>
                <BarChart3 className="w-4 h-4" aria-hidden="true" />
              </div>
              <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                {data.total_analyses}
              </span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <div className="flex items-center justify-between text-text-muted mb-micro">
                <span className="font-label text-label-md">Median Latency</span>
                <Clock className="w-4 h-4" aria-hidden="true" />
              </div>
              <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                {data.median_latency_ms !== null ? `${data.median_latency_ms.toFixed(1)} ms` : '—'}
              </span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <div className="flex items-center justify-between text-text-muted mb-micro">
                <span className="font-label text-label-md">Comparative Agreement</span>
                <Cpu className="w-4 h-4" aria-hidden="true" />
              </div>
              <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                {data.agreement_rate_pct !== null ? `${data.agreement_rate_pct.toFixed(1)}%` : '—'}
              </span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <div className="flex items-center justify-between text-text-muted mb-micro">
                <span className="font-label text-label-md">XAI Completion Rate</span>
                <Sparkles className="w-4 h-4" aria-hidden="true" />
              </div>
              <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                {data.xai_success_rate_pct !== null ? `${data.xai_success_rate_pct.toFixed(1)}%` : '—'}
              </span>
            </article>
          </section>

          <section className="grid grid-cols-1 md:grid-cols-2 gap-md">
            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-sm">
              <h2 className="font-title text-title-lg text-on-surface">Classifier Usage</h2>
              {data.model_usage.length === 0 ? (
                <p className="text-body-sm text-text-muted">No classifier runs yet.</p>
              ) : (
                <div className="space-y-xs">
                  {data.model_usage.map((item) => (
                    <div key={item.key} className="flex justify-between p-sm rounded-sm bg-surface border border-outline">
                      <span className="font-mono text-mono-sm text-on-surface">{item.key}</span>
                      <span className="font-label text-label-md text-primary tabular-nums">{item.count}</span>
                    </div>
                  ))}
                </div>
              )}
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-sm">
              <h2 className="font-title text-title-lg text-on-surface">XAI Technique Usage</h2>
              {data.xai_usage.length === 0 ? (
                <p className="text-body-sm text-text-muted">No XAI explanations generated yet.</p>
              ) : (
                <div className="space-y-xs">
                  {data.xai_usage.map((item) => (
                    <div key={item.key} className="flex justify-between p-sm rounded-sm bg-surface border border-outline">
                      <span className="font-mono text-mono-sm text-on-surface">{item.key}</span>
                      <span className="font-label text-label-md text-primary tabular-nums">{item.count}</span>
                    </div>
                  ))}
                </div>
              )}
            </article>
          </section>
        </>
      )}
    </AppShell>
  );
}
