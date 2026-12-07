import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, Download, Eye, FilePlus2, Loader2, RefreshCw, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';
import {
  ApiError,
  apiBlob,
  deleteBackendReport,
  generateBackendReport,
  listBackendAnalyses,
  listBackendReports,
  retryBackendReport,
} from '../../services/apiClient';

export function ReportCenterPage() {
  const { user } = useAuth();
  const { getPatientDisplay } = usePatientNameMap();
  const queryClient = useQueryClient();
  const [selectedAnalysisId, setSelectedAnalysisId] = useState('');
  const [bannerMessage, setBannerMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const reportsQuery = useQuery({
    queryKey: ['reports', user?.id],
    queryFn: ({ signal }) => listBackendReports({ limit: 50, offset: 0, signal }),
    enabled: Boolean(user?.id),
  });

  const analysesQuery = useQuery({
    queryKey: ['analyses-for-reports', user?.id],
    queryFn: ({ signal }) => listBackendAnalyses({ limit: 50, offset: 0, signal }),
    enabled: Boolean(user?.id),
  });

  const eligibleAnalyses = (analysesQuery.data?.items ?? []).filter(
    (a) => a.job_status === 'completed' || a.job_status === 'partial_success',
  );
  const effectiveAnalysisId =
    selectedAnalysisId && eligibleAnalyses.some((a) => a.analysis_id === selectedAnalysisId)
      ? selectedAnalysisId
      : eligibleAnalyses[0]?.analysis_id ?? '';

  const generateMutation = useMutation({
    mutationFn: (analysisId: string) =>
      generateBackendReport({ analysis_id: analysisId }),
    onSuccess: (created) => {
      setErrorMsg(null);
      setBannerMessage(
        `Report ${created.report_id} ready for analysis ${created.analysis_id}.`,
      );
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
    onError: (err: unknown) => {
      setErrorMsg(err instanceof ApiError ? err.detail : 'Failed to generate PDF report.');
    },
  });

  const retryMutation = useMutation({
    mutationFn: (reportId: string) => retryBackendReport(reportId),
    onSuccess: (updated) => {
      setErrorMsg(null);
      setBannerMessage(`Report ${updated.report_id} regenerated (${updated.status}).`);
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
    },
    onError: (err: unknown) => {
      setErrorMsg(err instanceof ApiError ? err.detail : 'Failed to retry report generation.');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (reportId: string) => deleteBackendReport(reportId),
    onSuccess: () => {
      setErrorMsg(null);
      setBannerMessage('Report removed from your workspace.');
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
    onError: (err: unknown) => {
      setErrorMsg(err instanceof ApiError ? err.detail : 'Failed to delete report.');
    },
  });

  const handleDownloadPdf = async (pdfUrl: string, reportId: string) => {
    try {
      setErrorMsg(null);
      const { blob } = await apiBlob(pdfUrl);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${reportId}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.detail : 'Failed to download PDF report.');
    }
  };

  const reports = reportsQuery.data?.items ?? [];

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Report Center' }]}>
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Report Center</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Structured A4 research PDF reports generated on the backend and stored in private R2 storage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <select
            aria-label="Select analysis for report generation"
            value={effectiveAnalysisId}
            onChange={(e) => setSelectedAnalysisId(e.target.value)}
            disabled={eligibleAnalyses.length === 0}
            className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface-card font-mono text-mono-sm text-on-surface disabled:opacity-50"
          >
            {eligibleAnalyses.length === 0 ? (
              <option value="">No completed analyses</option>
            ) : (
              eligibleAnalyses.map((a) => (
                <option key={a.analysis_id} value={a.analysis_id}>
                  {a.analysis_id} {a.patient_id ? `(${getPatientDisplay(a.patient_id)} · ${a.patient_id})` : '(Standalone)'}
                </option>
              ))
            )}
          </select>
          <button
            type="button"
            disabled={!effectiveAnalysisId || generateMutation.isPending}
            onClick={() => generateMutation.mutate(effectiveAnalysisId)}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover disabled:opacity-50 font-label text-label-lg"
          >
            <FilePlus2 className="w-4 h-4" aria-hidden="true" />
            {generateMutation.isPending ? 'Generating...' : 'Generate Report'}
          </button>
        </div>
      </div>

      {bannerMessage && (
        <div
          role="status"
          className="flex items-center justify-between gap-md p-md rounded-md bg-success-container text-on-success-container border border-success/30 font-body text-body-sm"
        >
          <span>{bannerMessage}</span>
          <button type="button" onClick={() => setBannerMessage(null)} className="font-label text-label-md">
            Dismiss
          </button>
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="flex items-center gap-xs p-md rounded-md bg-error-container/60 text-on-error-container border border-error/40 font-body text-body-sm"
        >
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{errorMsg}</span>
        </div>
      )}

      {reportsQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading PDF reports...</span>
        </div>
      ) : reports.length === 0 ? (
        <div className="bg-surface-card border border-outline rounded-md p-2xl text-center space-y-sm">
          <h2 className="font-title text-title-lg text-on-surface">No PDF reports generated yet</h2>
          <p className="font-body text-body-sm text-on-surface-variant">
            Select a completed or partial analysis above to generate an A4 research PDF report.
          </p>
        </div>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-outline bg-surface font-label text-label-md text-text-muted">
                <th className="py-sm px-md">Report ID</th>
                <th className="py-sm px-md">Analysis</th>
                <th className="py-sm px-md">Patient</th>
                <th className="py-sm px-md">Status</th>
                <th className="py-sm px-md">Updated</th>
                <th className="py-sm px-md text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline font-body text-body-sm">
              {reports.map((report) => (
                <tr key={report.report_id} className="hover:bg-surface-muted/40">
                  <td className="py-sm px-md font-mono text-mono-sm font-medium text-on-surface">
                    {report.report_id}
                  </td>
                  <td className="py-sm px-md font-mono text-mono-sm">
                    <Link to={`/results/${report.analysis_id}`} className="text-primary hover:underline">
                      {report.analysis_id}
                    </Link>
                  </td>
                  <td className="py-sm px-md text-on-surface-variant">
                    {report.patient_id ? (
                      <Link to={`/patients/${report.patient_id}`} className="hover:underline">
                        <span className="font-medium text-on-surface block">{getPatientDisplay(report.patient_id)}</span>
                        <span className="font-mono text-xs text-text-muted">{report.patient_id}</span>
                      </Link>
                    ) : (
                      'Standalone'
                    )}
                  </td>
                  <td className="py-sm px-md">
                    <StatusBadge
                      tone={report.status === 'ready' ? 'success' : 'error'}
                      label={report.status}
                    />
                  </td>
                  <td className="py-sm px-md tabular-nums text-text-muted">
                    {report.updated_at.slice(0, 16).replace('T', ' ')} UTC
                  </td>
                  <td className="py-sm px-md">
                    <div className="flex items-center justify-end gap-xs">
                      <Link
                        to={`/reports/${report.report_id}/preview`}
                        aria-label={`Preview ${report.report_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted"
                      >
                        <Eye className="w-4 h-4" aria-hidden="true" />
                      </Link>
                      {report.status === 'ready' && (
                        <button
                          type="button"
                          onClick={() => void handleDownloadPdf(report.pdf_url, report.report_id)}
                          aria-label={`Download ${report.report_id}`}
                          className="p-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted"
                        >
                          <Download className="w-4 h-4" aria-hidden="true" />
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={retryMutation.isPending}
                        onClick={() => retryMutation.mutate(report.report_id)}
                        aria-label={`Regenerate ${report.report_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted"
                      >
                        <RefreshCw className="w-4 h-4" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        disabled={deleteMutation.isPending}
                        onClick={() => deleteMutation.mutate(report.report_id)}
                        aria-label={`Delete ${report.report_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-error hover:bg-surface-muted"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </AppShell>
  );
}
