import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, Eye, FileText, Loader2, RotateCcw, Search } from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';
import {
  ApiError,
  generateBackendReport,
  listBackendAnalyses,
} from '../../services/apiClient';
import type { AnalysisMode, ModelId, XAITechnique } from '../../types/radiology';

type DateRangeFilter = 'all' | '7d' | '24h';
type LinkageFilter = 'all' | 'linked' | 'standalone';
type PredictionFilter = 'all' | 'PNEUMONIA' | 'NORMAL' | 'BLOCKED';

export function AnalysisHistoryPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const { getPatientDisplay } = usePatientNameMap();
  const [searchParams] = useSearchParams();

  const [query, setQuery] = useState(searchParams.get('q') ?? '');
  const [dateRange, setDateRange] = useState<DateRangeFilter>('all');
  const [modeFilter, setModeFilter] = useState<'all' | AnalysisMode>('all');
  const [modelFilter, setModelFilter] = useState<'all' | ModelId>('all');
  const [xaiFilter, setXaiFilter] = useState<'all' | XAITechnique>('all');
  const [predictionFilter, setPredictionFilter] = useState<PredictionFilter>('all');
  const [linkageFilter, setLinkageFilter] = useState<LinkageFilter>('all');
  const [pageOffset, setPageOffset] = useState(0);
  const [reportError, setReportError] = useState<string | null>(null);

  const pageSize = 20;

  const dateFrom = (() => {
    if (dateRange === '24h') {
      return new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString();
    }
    if (dateRange === '7d') {
      return new Date(Date.now() - 7 * 24 * 60 * 60 * 1000).toISOString();
    }
    return undefined;
  })();

  const analysesQuery = useQuery({
    queryKey: [
      'analyses',
      user?.id,
      query,
      dateRange,
      modeFilter,
      modelFilter,
      xaiFilter,
      predictionFilter,
      linkageFilter,
      pageOffset,
    ],
    queryFn: ({ signal }) =>
      listBackendAnalyses({
        q: query || undefined,
        mode: modeFilter === 'all' ? undefined : modeFilter,
        modelId: modelFilter === 'all' ? undefined : modelFilter,
        xaiTechnique: xaiFilter === 'all' ? undefined : xaiFilter,
        predictedClass: predictionFilter === 'all' ? undefined : predictionFilter,
        linkage: linkageFilter === 'all' ? undefined : linkageFilter,
        dateFrom,
        limit: pageSize,
        offset: pageOffset,
        signal,
      }),
    enabled: Boolean(user?.id),
  });

  const generateReportMutation = useMutation({
    mutationFn: (analysisId: string) =>
      generateBackendReport({ analysis_id: analysisId }),
    onSuccess: (report) => {
      setReportError(null);
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
      navigate(`/reports/${report.report_id}/preview`);
    },
    onError: (err: unknown) => {
      setReportError(err instanceof ApiError ? err.detail : 'Failed to generate PDF report.');
    },
  });

  const resetFilters = () => {
    setQuery('');
    setDateRange('all');
    setModeFilter('all');
    setModelFilter('all');
    setXaiFilter('all');
    setPredictionFilter('all');
    setLinkageFilter('all');
    setPageOffset(0);
  };

  const items = analysesQuery.data?.items ?? [];
  const total = analysesQuery.data?.total ?? 0;

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Analysis History' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Analysis History</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Browse, filter, and reopen saved chest X-ray analyses.
          </p>
        </div>
        <Link
          to="/studio/upload"
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg self-start"
        >
          New Analysis
        </Link>
      </div>

      {/* Filters */}
      <section className="bg-surface-card border border-outline rounded-md p-md shadow-sm space-y-md">
        <div className="flex flex-col md:flex-row gap-sm">
          <div className="relative flex-1">
            <Search
              className="w-4 h-4 text-text-muted absolute left-sm top-1/2 -translate-y-1/2"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPageOffset(0);
              }}
              placeholder="Search by analysis ID or patient ID..."
              className="w-full min-h-10 pl-9 pr-sm py-xs rounded-sm border border-outline bg-surface text-body-sm"
            />
          </div>
          <button
            type="button"
            onClick={resetFilters}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface text-on-surface font-label text-label-md hover:bg-surface-muted"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
            Reset Filters
          </button>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-xs">
          <select
            aria-label="Filter by date range"
            value={dateRange}
            onChange={(e) => {
              setDateRange(e.target.value as DateRangeFilter);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">Date: All Time</option>
            <option value="24h">Last 24 Hours</option>
            <option value="7d">Last 7 Days</option>
          </select>

          <select
            aria-label="Filter by mode"
            value={modeFilter}
            onChange={(e) => {
              setModeFilter(e.target.value as 'all' | AnalysisMode);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">Mode: All</option>
            <option value="quick">Quick</option>
            <option value="detailed">Detailed</option>
            <option value="comparative">Comparative</option>
          </select>

          <select
            aria-label="Filter by model"
            value={modelFilter}
            onChange={(e) => {
              setModelFilter(e.target.value as 'all' | ModelId);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">Model: All</option>
            <option value="resnet18">resnet18</option>
            <option value="densenet121">densenet121</option>
            <option value="vgg16">vgg16</option>
            <option value="davit_tiny">davit_tiny</option>
          </select>

          <select
            aria-label="Filter by XAI technique"
            value={xaiFilter}
            onChange={(e) => {
              setXaiFilter(e.target.value as 'all' | XAITechnique);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">XAI: All</option>
            <option value="gradcam">Grad-CAM</option>
            <option value="gradcam_plus">Grad-CAM++</option>
            <option value="lime">LIME</option>
            <option value="shap">SHAP</option>
          </select>

          <select
            aria-label="Filter by prediction"
            value={predictionFilter}
            onChange={(e) => {
              setPredictionFilter(e.target.value as PredictionFilter);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">Outcome: All</option>
            <option value="PNEUMONIA">PNEUMONIA</option>
            <option value="NORMAL">NORMAL</option>
            <option value="BLOCKED">Blocked / Failed</option>
          </select>

          <select
            aria-label="Filter by patient linkage"
            value={linkageFilter}
            onChange={(e) => {
              setLinkageFilter(e.target.value as LinkageFilter);
              setPageOffset(0);
            }}
            className="min-h-9 px-xs rounded-sm border border-outline bg-surface text-body-sm"
          >
            <option value="all">Linkage: All</option>
            <option value="linked">Patient-Linked</option>
            <option value="standalone">Standalone</option>
          </select>
        </div>
      </section>

      {reportError && (
        <div className="p-sm rounded-sm bg-error-container/60 border border-error/40 text-on-error-container text-body-sm flex items-center gap-xs">
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{reportError}</span>
        </div>
      )}

      {analysesQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading analysis history...</span>
        </div>
      ) : analysesQuery.isError ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container flex items-center justify-between">
          <span>Failed to load analysis history.</span>
          <button
            type="button"
            onClick={() => void analysesQuery.refetch()}
            className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
          >
            Retry
          </button>
        </div>
      ) : items.length === 0 ? (
        <div className="bg-surface-card border border-outline rounded-md p-2xl text-center space-y-sm">
          <h2 className="font-title text-title-lg text-on-surface">No analyses found</h2>
          <p className="font-body text-body-sm text-on-surface-variant">
            No backend analysis jobs match your active filters yet.
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Start New Analysis
          </Link>
        </div>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-outline bg-surface font-label text-label-md text-text-muted">
                <th className="py-sm px-md">Analysis ID</th>
                <th className="py-sm px-md">Patient</th>
                <th className="py-sm px-md">Mode</th>
                <th className="py-sm px-md">Models</th>
                <th className="py-sm px-md">Status</th>
                <th className="py-sm px-md">Submitted</th>
                <th className="py-sm px-md text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline font-body text-body-sm">
              {items.map((job) => {
                const mode = (job.request_config?.mode as string) || job.result?.mode || '—';
                const models = job.result
                  ? Object.keys(job.result.predictions)
                  : ((job.request_config?.model_ids as string[]) ?? []);
                const canReport =
                  job.job_status === 'completed' || job.job_status === 'partial_success';
                return (
                  <tr key={job.analysis_id} className="hover:bg-surface-muted/40">
                    <td className="py-sm px-md font-mono text-mono-sm">
                      <Link
                        to={`/results/${job.analysis_id}`}
                        className="text-primary hover:underline font-medium"
                      >
                        {job.analysis_id}
                      </Link>
                    </td>
                    <td className="py-sm px-md text-on-surface-variant">
                      {job.patient_id ? (
                        <Link to={`/patients/${job.patient_id}`} className="hover:underline">
                          <span className="font-medium text-on-surface block">{getPatientDisplay(job.patient_id)}</span>
                          <span className="font-mono text-xs text-text-muted">{job.patient_id}</span>
                        </Link>
                      ) : (
                        'Standalone'
                      )}
                    </td>
                    <td className="py-sm px-md capitalize text-on-surface">{mode}</td>
                    <td className="py-sm px-md font-mono text-xs text-on-surface-variant">
                      {models.length > 0 ? models.join(', ') : '—'}
                    </td>
                    <td className="py-sm px-md">
                      <StatusBadge
                        tone={
                          job.job_status === 'completed'
                            ? 'success'
                            : job.job_status === 'partial_success'
                              ? 'warning'
                              : job.job_status === 'failed'
                                ? 'error'
                                : 'neutral'
                        }
                        label={job.job_status.replace('_', ' ')}
                      />
                    </td>
                    <td className="py-sm px-md tabular-nums text-text-muted">
                      {job.submitted_at.slice(0, 16).replace('T', ' ')} UTC
                    </td>
                    <td className="py-sm px-md">
                      <div className="flex items-center justify-end gap-xs">
                        <Link
                          to={`/results/${job.analysis_id}`}
                          aria-label={`Open ${job.analysis_id}`}
                          className="inline-flex items-center gap-micro px-xs py-micro rounded-xs text-primary hover:bg-surface-muted font-label text-label-md"
                        >
                          <Eye className="w-4 h-4" aria-hidden="true" />
                          <span>View</span>
                        </Link>
                        {canReport && (
                          <button
                            type="button"
                            disabled={generateReportMutation.isPending}
                            onClick={() => generateReportMutation.mutate(job.analysis_id)}
                            className="inline-flex items-center gap-micro px-xs py-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted font-label text-label-md"
                          >
                            <FileText className="w-4 h-4" aria-hidden="true" />
                            <span>PDF</span>
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          {total > pageSize && (
            <div className="p-sm border-t border-outline flex items-center justify-between text-body-sm text-text-muted">
              <span>
                Showing {pageOffset + 1}–{Math.min(pageOffset + pageSize, total)} of {total}
              </span>
              <div className="flex items-center gap-xs">
                <button
                  type="button"
                  disabled={pageOffset === 0}
                  onClick={() => setPageOffset((o) => Math.max(0, o - pageSize))}
                  className="px-sm py-micro rounded-sm border border-outline disabled:opacity-50"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={pageOffset + pageSize >= total}
                  onClick={() => setPageOffset((o) => o + pageSize)}
                  className="px-sm py-micro rounded-sm border border-outline disabled:opacity-50"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </section>
      )}
    </AppShell>
  );
}
