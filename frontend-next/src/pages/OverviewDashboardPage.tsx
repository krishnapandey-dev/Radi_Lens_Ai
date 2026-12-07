import { useQuery } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  Flag,
  FolderKanban,
  Loader2,
  Plus,
  ScanLine,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AppShell } from '../components/ui/AppShell';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useAuth } from '../context/AuthContext';
import { usePatientNameMap } from '../hooks/usePatientNameMap';
import { fetchDashboard, fetchModels } from '../services/apiClient';

export function OverviewDashboardPage() {
  const { user, profile } = useAuth();
  const { getPatientDisplay } = usePatientNameMap();

  const dashboardQuery = useQuery({
    queryKey: ['dashboard', user?.id],
    queryFn: ({ signal }) => fetchDashboard(signal),
    enabled: Boolean(user?.id),
  });

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: ({ signal }) => fetchModels(signal),
    staleTime: 60_000,
  });

  const data = dashboardQuery.data;
  const availableModels = (modelsQuery.data ?? []).filter((m) => m.checkpoint_available).length;
  const totalModels = (modelsQuery.data ?? []).length;

  return (
    <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Overview' }]}>
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            Welcome back, {profile?.display_name || 'Researcher'}
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant tabular-nums">
            {profile?.institution ? `${profile.institution} · ` : ''}Individual Research Workspace
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-sm">
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
            <span>New Analysis</span>
          </Link>
        </div>
      </div>

      {dashboardQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading workspace dashboard...</span>
        </div>
      ) : dashboardQuery.isError ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container flex items-center justify-between gap-sm">
          <div className="flex items-center gap-xs">
            <AlertCircle className="w-5 h-5 shrink-0" aria-hidden="true" />
            <span>Failed to load workspace dashboard metrics.</span>
          </div>
          <button
            type="button"
            onClick={() => void dashboardQuery.refetch()}
            className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
          >
            Retry
          </button>
        </div>
      ) : !data || data.empty ? (
        <div className="bg-surface-card border border-outline rounded-md p-2xl text-center flex flex-col items-center gap-md shadow-sm">
          <div className="w-12 h-12 rounded-full bg-primary-container text-primary flex items-center justify-center">
            <ScanLine className="w-6 h-6" aria-hidden="true" />
          </div>
          <div className="max-w-md">
            <h2 className="font-headline text-headline-md text-on-surface mb-xs">
              Start your first chest radiograph analysis
            </h2>
            <p className="font-body text-body-md text-on-surface-variant">
              Your research workspace is ready. Upload a frontal JPEG or PNG radiograph to run classification, lung segmentation, and explainability maps.
            </p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-sm">
            <Link
              to="/studio/upload"
              className="inline-flex items-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
            >
              <Plus className="w-[18px] h-[18px]" aria-hidden="true" />
              <span>Upload Radiograph</span>
            </Link>
            <Link
              to="/patients/new"
              className="inline-flex items-center gap-xs min-h-10 px-lg py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
            >
              <span>Add Patient Record</span>
            </Link>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-lg">
          {/* KPI Grid */}
          <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md" aria-label="Workspace summary metrics">
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-micro">
              <span className="font-label text-label-md text-text-muted">Total Analyses</span>
              <div className="flex items-baseline justify-between">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {data.total_analyses}
                </span>
                <span className="font-label text-label-md text-success tabular-nums">
                  {data.completed_analyses} completed
                </span>
              </div>
              <span className="font-body text-body-sm text-text-muted tabular-nums">
                {data.partial_analyses} partial · {data.failed_analyses} failed · {data.in_progress_analyses} active
              </span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-micro">
              <span className="font-label text-label-md text-text-muted">Pneumonia Flagged</span>
              <div className="flex items-baseline justify-between">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {data.pneumonia_flagged_analyses}
                </span>
                <span className="inline-flex items-center gap-micro font-label text-label-md text-on-surface-variant">
                  <Flag className="w-3.5 h-3.5 text-warning" aria-hidden="true" />
                  Raw score &ge; threshold
                </span>
              </div>
              <span className="font-body text-body-sm text-text-muted">Research flag only</span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-micro">
              <span className="font-label text-label-md text-text-muted">Patient Records</span>
              <div className="flex items-baseline justify-between">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {data.total_patients}
                </span>
                <span className="font-label text-label-md text-primary tabular-nums">
                  {data.active_patients} active
                </span>
              </div>
              <span className="font-body text-body-sm text-text-muted">Registered patients</span>
            </article>

            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-micro">
              <span className="font-label text-label-md text-text-muted">Reports &amp; Models</span>
              <div className="flex items-baseline justify-between">
                <span className="font-headline text-headline-lg text-on-surface tabular-nums">
                  {data.reports_generated}
                </span>
                <span className="font-label text-label-md text-on-surface-variant tabular-nums">
                  {totalModels > 0 ? `${availableModels}/${totalModels} models ready` : 'Loading models'}
                </span>
              </div>
              <span className="font-body text-body-sm text-text-muted">A4 PDFs in private storage</span>
            </article>
          </section>

          {/* Charts */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
            <article className="lg:col-span-7 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
              <div className="flex items-center justify-between">
                <h2 className="font-title text-title-lg text-on-surface">Analysis Activity</h2>
                <Link to="/analytics" className="font-label text-label-md text-primary hover:underline">
                  View Analytics
                </Link>
              </div>
              {data.activity_series.length === 0 ? (
                <p className="text-body-sm text-text-muted py-lg text-center">No daily activity points yet.</p>
              ) : (
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.activity_series} margin={{ top: 4, right: 12, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                      <XAxis dataKey="date" tick={{ fontSize: 12, fill: '#64748B' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#64748B' }} />
                      <Tooltip contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }} />
                      <Bar dataKey="completed" name="Completed" fill="#0369A1" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="partial_success" name="Partial" fill="#D97706" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="failed" name="Failed" fill="#DC2626" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </article>

            <article className="lg:col-span-5 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
              <div className="flex items-center justify-between">
                <h2 className="font-title text-title-lg text-on-surface">Classifier Usage</h2>
                <Link to="/models" className="font-label text-label-md text-primary hover:underline">
                  Model Library
                </Link>
              </div>
              {data.model_usage.length === 0 ? (
                <p className="text-body-sm text-text-muted py-lg text-center">No classifier runs recorded yet.</p>
              ) : (
                <div className="space-y-sm">
                  {data.model_usage.map((m) => (
                    <div key={m.key} className="flex items-center justify-between p-sm rounded-sm bg-surface border border-outline">
                      <span className="font-mono text-mono-sm text-on-surface">{m.key}</span>
                      <span className="font-label text-label-md text-primary tabular-nums">{m.count} run(s)</span>
                    </div>
                  ))}
                </div>
              )}
            </article>
          </section>

          {/* Recent Analyses & Quick Actions */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-md">
            <article className="lg:col-span-8 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
              <div className="flex items-center justify-between">
                <h2 className="font-title text-title-lg text-on-surface">Recent Analyses</h2>
                <Link to="/history" className="font-label text-label-md text-primary hover:underline">
                  All History
                </Link>
              </div>
              <div className="divide-y divide-outline">
                {data.recent_analyses.map((run) => (
                  <div key={run.analysis_id} className="py-sm flex flex-col sm:flex-row sm:items-center justify-between gap-xs">
                    <div className="space-y-micro">
                      <div className="flex items-center gap-xs">
                        <Link
                          to={`/results/${run.analysis_id}`}
                          className="font-mono text-mono-sm text-primary hover:underline font-medium"
                        >
                          {run.analysis_id}
                        </Link>
                        <StatusBadge
                          tone={
                            run.job_status === 'completed'
                              ? 'success'
                              : run.job_status === 'partial_success'
                                ? 'warning'
                                : run.job_status === 'failed'
                                  ? 'error'
                                  : 'neutral'
                          }
                          label={run.job_status.replace('_', ' ')}
                          icon={run.job_status === 'completed' ? CheckCircle2 : Clock}
                        />
                      </div>
                      <p className="text-xs text-text-muted">
                        {run.patient_id ? `${getPatientDisplay(run.patient_id)} (${run.patient_id})` : 'Standalone'} ·{' '}
                        {run.submitted_at.slice(0, 16).replace('T', ' ')} UTC
                      </p>
                    </div>
                    <Link
                      to={`/results/${run.analysis_id}`}
                      className="inline-flex items-center gap-micro font-label text-label-md text-primary hover:underline"
                    >
                      <span>Open</span>
                      <ArrowRight className="w-4 h-4" aria-hidden="true" />
                    </Link>
                  </div>
                ))}
              </div>
            </article>

            <article className="lg:col-span-4 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm">
              <h2 className="font-title text-title-lg text-on-surface">Workspace Shortcuts</h2>
              <Link
                to="/studio/upload"
                className="p-sm rounded-sm border border-outline bg-surface hover:bg-surface-muted flex items-center justify-between"
              >
                <span className="inline-flex items-center gap-xs font-label text-label-md text-on-surface">
                  <ScanLine className="w-4 h-4 text-primary" aria-hidden="true" />
                  New Radiograph Analysis
                </span>
                <ArrowRight className="w-4 h-4 text-text-muted" aria-hidden="true" />
              </Link>
              <Link
                to="/patients"
                className="p-sm rounded-sm border border-outline bg-surface hover:bg-surface-muted flex items-center justify-between"
              >
                <span className="inline-flex items-center gap-xs font-label text-label-md text-on-surface">
                  <FolderKanban className="w-4 h-4 text-primary" aria-hidden="true" />
                  Patient Registry
                </span>
                <ArrowRight className="w-4 h-4 text-text-muted" aria-hidden="true" />
              </Link>
              <Link
                to="/reports"
                className="p-sm rounded-sm border border-outline bg-surface hover:bg-surface-muted flex items-center justify-between"
              >
                <span className="inline-flex items-center gap-xs font-label text-label-md text-on-surface">
                  <FileText className="w-4 h-4 text-primary" aria-hidden="true" />
                  PDF Report Center
                </span>
                <ArrowRight className="w-4 h-4 text-text-muted" aria-hidden="true" />
              </Link>
            </article>
          </section>
        </div>
      )}
    </AppShell>
  );
}
