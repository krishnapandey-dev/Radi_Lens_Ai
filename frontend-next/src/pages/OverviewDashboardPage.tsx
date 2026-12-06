import { useQuery } from '@tanstack/react-query';
import {
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  Flag,
  FolderKanban,
  Info,
  Plus,
  ScanLine,
} from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AppShell } from '../components/ui/AppShell';
import { StatusBadge } from '../components/ui/StatusBadge';
import { DASHBOARD_ACTIVITY_SERIES, DASHBOARD_MODEL_USAGE } from '../data/mockData';
import { listMockAnalyses, listMockPatients } from '../services/analysisService';

export function OverviewDashboardPage() {
  const [viewState, setViewState] = useState<'demo' | 'empty'>('demo');
  const [dateRange, setDateRange] = useState('Last 30 days');

  const { data: recentAnalyses = [] } = useQuery({
    queryKey: ['mock-analyses'],
    queryFn: listMockAnalyses,
  });

  const { data: patients = [] } = useQuery({
    queryKey: ['mock-patients'],
    queryFn: listMockPatients,
  });

  return (
    <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Overview' }]}>
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Welcome back, Dr. Vance</h1>
          <p className="font-body text-body-sm text-on-surface-variant tabular-nums">
            Individual Research Workspace · Prototype Dashboard
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-sm">
          <div className="inline-flex rounded-sm border border-outline bg-surface-card p-micro" role="group" aria-label="Dashboard data state">
            <button
              type="button"
              onClick={() => setViewState('demo')}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                viewState === 'demo' ? 'bg-primary text-on-primary' : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Demo Data
            </button>
            <button
              type="button"
              onClick={() => setViewState('empty')}
              className={`px-sm py-micro rounded-xs font-label text-label-md ${
                viewState === 'empty' ? 'bg-primary text-on-primary' : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              Empty State
            </button>
          </div>
          <select
            aria-label="Date range"
            value={dateRange}
            onChange={(e) => setDateRange(e.target.value)}
            className="min-h-10 px-sm py-micro rounded-sm bg-surface-card border border-outline font-label text-label-md text-on-surface focus:border-primary focus:ring-2 focus:ring-primary/20"
          >
            <option>Last 30 days</option>
            <option>Last 7 days</option>
            <option>Last 90 days</option>
          </select>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>New Analysis</span>
          </Link>
        </div>
      </div>

      {viewState === 'demo' ? (
        <div className="flex flex-col gap-lg">
          {/* Demo Data Notice */}
          <div className="px-md py-xs rounded-sm bg-warning-container/60 border border-warning/30 flex items-center justify-between gap-sm">
            <div className="flex items-center gap-xs font-body text-body-sm text-on-warning-container">
              <Info className="w-[18px] h-[18px] shrink-0" aria-hidden="true" />
              <span>
                Displaying illustrative demo records ({dateRange}). Metrics reflect simulated research runs, not confirmed clinical diagnoses.
              </span>
            </div>
            <span className="font-label text-label-md text-on-warning-container shrink-0">Demo Data</span>
          </div>

          {/* 4 KPI Metric Cards */}
          <section aria-label="Key metrics" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <span className="font-label text-label-md text-on-surface-variant">Total Analyses</span>
                <ScanLine className="w-5 h-5 text-primary" aria-hidden="true" />
              </div>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">148</span>
                <span className="font-label text-label-md text-text-muted">Demo</span>
              </div>
              <p className="font-body text-body-sm text-text-muted tabular-nums">142 completed · 4 pending · 2 partial</p>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <span className="font-label text-label-md text-on-surface-variant">Patient Records</span>
                <FolderKanban className="w-5 h-5 text-primary" aria-hidden="true" />
              </div>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">42</span>
                <span className="font-label text-label-md text-text-muted">Demo</span>
              </div>
              <p className="font-body text-body-sm text-text-muted tabular-nums">Pseudonymous IDs · 26 standalone runs</p>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <span className="font-label text-label-md text-on-surface-variant">Pneumonia Predictions</span>
                <Flag className="w-5 h-5 text-error" aria-hidden="true" />
              </div>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">59</span>
                <span className="font-label text-label-md text-text-muted">Demo</span>
              </div>
              <p className="font-body text-body-sm text-text-muted tabular-nums">Model-flagged outputs (not confirmed)</p>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <span className="font-label text-label-md text-on-surface-variant">Reports Generated</span>
                <FileText className="w-5 h-5 text-primary" aria-hidden="true" />
              </div>
              <div className="flex items-baseline gap-xs">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">31</span>
                <span className="font-label text-label-md text-text-muted">Demo</span>
              </div>
              <p className="font-body text-body-sm text-text-muted tabular-nums">A4 PDF research summaries</p>
            </article>
          </section>

          {/* Charts Row */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
            <article className="lg:col-span-7 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="font-title text-title-lg text-on-surface">Analysis Activity Over Time</h2>
                  <p className="font-body text-body-sm text-text-muted">Daily chest X-ray research runs (Demo)</p>
                </div>
                <span className="font-label text-label-md text-primary bg-primary-container px-xs py-micro rounded-full">
                  Last 7 days
                </span>
              </div>
              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={DASHBOARD_ACTIVITY_SERIES} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="day" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={{ stroke: '#E2E8F0' }} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} />
                    <Tooltip
                      cursor={{ fill: '#F1F5F9' }}
                      contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }}
                    />
                    <Bar dataKey="analyses" name="Demo Runs" fill="#0369A1" radius={[4, 4, 0, 0]} maxBarSize={36} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </article>

            <article className="lg:col-span-5 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col justify-between gap-md">
              <div>
                <h2 className="font-title text-title-lg text-on-surface">Model Usage &amp; Output Distribution</h2>
                <p className="font-body text-body-sm text-text-muted">Classifier runs across 148 demo analyses</p>
              </div>
              <div className="space-y-sm">
                {DASHBOARD_MODEL_USAGE.map((m) => (
                  <div key={m.modelId}>
                    <div className="flex justify-between font-body text-body-sm mb-micro">
                      <span className="font-mono text-mono-sm">{m.modelId}</span>
                      <span className="tabular-nums text-on-surface-variant">{m.runs} runs</span>
                    </div>
                    <div className="h-2 bg-surface-muted rounded-full overflow-hidden">
                      <div className="h-full bg-primary rounded-full" style={{ width: `${m.pct}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="pt-sm border-t border-outline flex items-center justify-between font-body text-body-sm">
                <span className="text-on-success-container bg-success-container px-xs py-micro rounded-full font-label text-label-md tabular-nums">
                  NORMAL: 60%
                </span>
                <span className="text-on-error-container bg-error-container px-xs py-micro rounded-full font-label text-label-md tabular-nums">
                  PNEUMONIA: 40%
                </span>
              </div>
            </article>
          </section>

          {/* Recent Analyses Table + Side Modules */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
            <article className="lg:col-span-8 bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden flex flex-col">
              <div className="px-lg py-md border-b border-outline flex items-center justify-between">
                <h2 className="font-title text-title-lg text-on-surface">Recent Analyses (Demo)</h2>
                <Link to="/history" className="font-label text-label-md text-primary hover:underline">
                  View all history
                </Link>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-surface-muted border-b border-outline">
                    <tr>
                      <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Analysis ID</th>
                      <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Patient / Scope</th>
                      <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Mode</th>
                      <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Output</th>
                      <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-outline">
                    {recentAnalyses.map((item) => {
                      const firstPred = Object.values(item.predictions)[0];
                      return (
                        <tr key={item.request_id} className="hover:bg-surface/60">
                          <td className="px-md py-sm font-mono text-mono-sm">
                            <Link to={`/results/${item.request_id}`} className="text-primary hover:underline">
                              {item.request_id}
                            </Link>
                          </td>
                          <td className="px-md py-sm font-body text-body-sm text-on-surface-variant">
                            {item.patient_id ?? 'Standalone'}
                          </td>
                          <td className="px-md py-sm font-body text-body-sm text-on-surface-variant capitalize">
                            {item.mode}
                          </td>
                          <td className="px-md py-sm font-body text-body-sm text-on-surface tabular-nums">
                            {firstPred
                              ? `${firstPred.predicted_class} (${firstPred.pneumonia_probability?.toFixed(2)})`
                              : 'Pending'}
                          </td>
                          <td className="px-md py-sm">
                            <StatusBadge tone="success" label="Completed" icon={CheckCircle2} />
                          </td>
                        </tr>
                      );
                    })}
                    <tr className="hover:bg-surface/60">
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface">ANL-2026-0840</td>
                      <td className="px-md py-sm font-body text-body-sm text-on-surface-variant">PT-0488</td>
                      <td className="px-md py-sm font-body text-body-sm text-on-surface-variant">Comparative</td>
                      <td className="px-md py-sm font-body text-body-sm text-text-muted">Running XAI…</td>
                      <td className="px-md py-sm">
                        <StatusBadge tone="warning" label="Pending" icon={Clock} />
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </article>

            <div className="lg:col-span-4 flex flex-col gap-md">
              <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-sm">
                <h2 className="font-title text-title-md text-on-surface">Pending Analysis Jobs</h2>
                <div className="p-sm rounded-sm bg-surface border border-outline flex items-center justify-between">
                  <div>
                    <p className="font-mono text-mono-sm text-on-surface">ANL-2026-0840</p>
                    <p className="font-body text-body-sm text-text-muted">Generating SHAP attributions</p>
                  </div>
                  <StatusBadge tone="warning" label="Running" icon={Clock} />
                </div>
              </article>

              <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-sm">
                <div className="flex items-center justify-between">
                  <h2 className="font-title text-title-md text-on-surface">Recent Patient Records</h2>
                  <Link to="/patients" className="font-label text-label-md text-primary hover:underline">
                    Registry
                  </Link>
                </div>
                <ul className="divide-y divide-outline font-body text-body-sm">
                  {patients.slice(0, 3).map((pt) => (
                    <li key={pt.id} className="py-xs flex items-center justify-between">
                      <Link to={`/patients/${pt.id}`} className="font-mono text-mono-sm text-primary hover:underline">
                        {pt.id}
                      </Link>
                      <span className="text-text-muted tabular-nums">{pt.priorAnalyses} analyses</span>
                    </li>
                  ))}
                </ul>
              </article>

              <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs">
                <h2 className="font-title text-title-md text-on-surface">Quick Links</h2>
                <Link
                  to="/results/ANL-2026-0842/comparison"
                  className="flex items-center justify-between p-xs rounded-sm hover:bg-surface-muted font-label text-label-md text-primary"
                >
                  <span>Compare Supported Models</span>
                  <ArrowRight className="w-4 h-4" aria-hidden="true" />
                </Link>
                <Link
                  to="/help"
                  className="flex items-center justify-between p-xs rounded-sm hover:bg-surface-muted font-label text-label-md text-primary"
                >
                  <span>Explainability Methodology Docs</span>
                  <ArrowRight className="w-4 h-4" aria-hidden="true" />
                </Link>
              </article>
            </div>
          </section>
        </div>
      ) : (
        /* Empty State */
        <div className="bg-surface-card border border-outline rounded-md p-xl text-center flex flex-col items-center gap-md max-w-2xl mx-auto my-lg">
          <div className="w-12 h-12 rounded-full bg-primary-container text-on-primary-container flex items-center justify-center">
            <ScanLine className="w-6 h-6" aria-hidden="true" />
          </div>
          <div>
            <h2 className="font-headline text-headline-md text-on-surface mb-xs">Start Your First Analysis</h2>
            <p className="font-body text-body-md text-on-surface-variant max-w-lg">
              You have 0 analyses, 0 patient records, and 0 generated reports. Upload a frontal chest X-ray to explore multi-model predictions and visual explanations.
            </p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-sm">
            <Link
              to="/studio/upload"
              className="inline-flex items-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
            >
              <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
              <span>Start Your First Analysis</span>
            </Link>
            <Link
              to="/help"
              className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-surface-card border border-outline text-on-surface font-label text-label-lg hover:bg-surface-muted"
            >
              Read Image Requirements
            </Link>
          </div>
        </div>
      )}
    </AppShell>
  );
}
