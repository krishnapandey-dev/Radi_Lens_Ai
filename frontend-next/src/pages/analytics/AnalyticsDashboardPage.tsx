import { AlertTriangle, BarChart3, Clock, Cpu, Sparkles } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import { DASHBOARD_MODEL_USAGE, XAI_METHODS } from '../../mocks/mockData';

type AnalyticsRange = '7d' | '30d' | 'all';

export function AnalyticsDashboardPage() {
  const { analyses } = useStudio();
  const [range, setRange] = useState<AnalyticsRange>('30d');

  const stats = useMemo(() => {
    const runs = Object.values(analyses);
    const total = runs.length;
    const latencies = runs.map((r) => r.total_latency_ms).sort((a, b) => a - b);
    const medianLatency =
      latencies.length > 0 ? latencies[Math.floor(latencies.length / 2)] : 0;

    const comparativeRuns = runs.filter((r) => r.comparison !== null);
    const unanimousCount = comparativeRuns.filter(
      (r) => r.comparison?.unanimous_agreement === true,
    ).length;
    const agreementPct =
      comparativeRuns.length > 0
        ? Math.round((unanimousCount / comparativeRuns.length) * 100)
        : 100;

    const totalExplanations = runs.reduce((acc, r) => acc + r.explanations.length, 0);
    const okExplanations = runs.reduce(
      (acc, r) => acc + r.explanations.filter((e) => e.status === 'success').length,
      0,
    );
    const xaiSuccessPct =
      totalExplanations > 0 ? Math.round((okExplanations / totalExplanations) * 100) : 100;

    const xaiCounts: Record<string, number> = {
      gradcam: 0,
      gradcam_plus: 0,
      lime: 0,
      shap: 0,
    };
    runs.forEach((r) => {
      r.explanations.forEach((e) => {
        xaiCounts[e.technique] = (xaiCounts[e.technique] ?? 0) + 1;
      });
    });

    return { total, medianLatency, agreementPct, xaiSuccessPct, xaiCounts };
  }, [analyses]);

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Analytics' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            Operational Analytics
          </h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Session throughput, latency, model consensus, and XAI execution telemetry (demo session).
          </p>
        </div>

        <div className="inline-flex rounded-sm border border-outline bg-surface-card p-micro self-start">
          {(
            [
              { id: '7d', label: '7 Days' },
              { id: '30d', label: '30 Days' },
              { id: 'all', label: 'All Session' },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setRange(opt.id)}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                range === opt.id
                  ? 'bg-primary-container text-on-primary-container'
                  : 'text-on-surface-variant hover:text-on-surface'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* 4 Operational KPIs */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs">
          <div className="flex items-center justify-between">
            <span className="font-label text-label-md text-text-muted">In-Session Analyses</span>
            <BarChart3 className="w-4 h-4 text-primary" aria-hidden="true" />
          </div>
          <span className="font-headline text-headline-lg text-on-surface tabular-nums">
            {stats.total}
          </span>
          <span className="font-body text-body-sm text-on-surface-variant">
            Window: {range === 'all' ? 'All Session' : range.toUpperCase()} (Demo)
          </span>
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs">
          <div className="flex items-center justify-between">
            <span className="font-label text-label-md text-text-muted">Median Latency</span>
            <Clock className="w-4 h-4 text-primary" aria-hidden="true" />
          </div>
          <span className="font-headline text-headline-lg text-on-surface tabular-nums">
            {stats.medianLatency} ms
          </span>
          <span className="font-body text-body-sm text-on-surface-variant">
            Simulated CPU-first execution
          </span>
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs">
          <div className="flex items-center justify-between">
            <span className="font-label text-label-md text-text-muted">Comparative Consensus</span>
            <Cpu className="w-4 h-4 text-success" aria-hidden="true" />
          </div>
          <span className="font-headline text-headline-lg text-on-surface tabular-nums">
            {stats.agreementPct}%
          </span>
          <span className="font-body text-body-sm text-on-surface-variant">
            Unanimous comparative runs
          </span>
        </article>

        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs">
          <div className="flex items-center justify-between">
            <span className="font-label text-label-md text-text-muted">XAI Completion Rate</span>
            <Sparkles className="w-4 h-4 text-primary" aria-hidden="true" />
          </div>
          <span className="font-headline text-headline-lg text-on-surface tabular-nums">
            {stats.xaiSuccessPct}%
          </span>
          <span className="font-body text-body-sm text-on-surface-variant">
            Attribution maps generated cleanly
          </span>
        </article>
      </section>

      {/* Usage Breakdown + Honest Evaluation Metrics Notice */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-title text-title-lg text-on-surface">XAI Technique Usage</h2>
              <p className="font-body text-body-sm text-on-surface-variant">
                Attribution methods executed across current session runs.
              </p>
            </div>
            <StatusBadge tone="primary" label="Demo Telemetry" />
          </div>

          <div className="flex flex-col gap-sm">
            {XAI_METHODS.map((method) => {
              const count = stats.xaiCounts[method.id] ?? 0;
              const maxCount = Math.max(1, ...Object.values(stats.xaiCounts));
              const pct = Math.round((count / maxCount) * 100);
              return (
                <div key={method.id} className="flex flex-col gap-micro">
                  <div className="flex items-center justify-between font-body text-body-sm">
                    <span className="font-medium text-on-surface">{method.name}</span>
                    <span className="font-mono text-mono-sm text-on-surface-variant tabular-nums">
                      {count} run(s)
                    </span>
                  </div>
                  <div className="h-2.5 rounded-full bg-surface-muted overflow-hidden">
                    <div
                      className="h-full rounded-full bg-primary transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="pt-sm border-t border-outline">
            <h3 className="font-label text-label-md text-text-muted mb-xs">
              Baseline Model Distribution (Illustrative Demo)
            </h3>
            <div className="grid grid-cols-2 gap-xs">
              {DASHBOARD_MODEL_USAGE.map((m) => (
                <div
                  key={m.modelId}
                  className="p-xs rounded-sm bg-surface border border-outline flex items-center justify-between"
                >
                  <span className="font-mono text-mono-sm text-on-surface">{m.modelId}</span>
                  <span className="font-mono text-mono-sm text-text-muted tabular-nums">
                    {m.runs} runs
                  </span>
                </div>
              ))}
            </div>
          </div>
        </article>

        {/* Honest Unavailable Clinical Metrics Card */}
        <article className="bg-surface-card border border-warning/40 rounded-md p-lg shadow-sm flex flex-col justify-between gap-md">
          <div className="flex flex-col gap-sm">
            <div className="flex items-center gap-xs">
              <AlertTriangle className="w-5 h-5 text-warning" aria-hidden="true" />
              <h2 className="font-title text-title-lg text-on-surface">
                Model Evaluation Metrics — Unavailable
              </h2>
            </div>
            <p className="font-body text-body-md text-on-surface-variant leading-relaxed">
              Ground-truth diagnostic sensitivity, specificity, and ROC-AUC are intentionally not displayed because RadiLens V2 does not collect verified clinical labels during interactive research sessions.
            </p>
            <div className="p-sm rounded-sm bg-surface border border-outline font-body text-body-sm text-on-surface-variant">
              <strong>Policy:</strong> Raw softmax probabilities and experimental attribution coverage proxies must never be presented as calibrated clinical accuracy or validated RALE severity scores.
            </div>
          </div>

          <div className="flex flex-wrap gap-sm pt-sm border-t border-outline">
            <Link
              to="/models"
              className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg inline-flex items-center"
            >
              Inspect Model Library
            </Link>
            <Link
              to="/help"
              className="min-h-10 px-md py-xs rounded-sm bg-primary-container text-on-primary-container hover:bg-primary/20 font-label text-label-lg inline-flex items-center"
            >
              Read Methodology & Limits
            </Link>
          </div>
        </article>
      </div>
    </AppShell>
  );
}
