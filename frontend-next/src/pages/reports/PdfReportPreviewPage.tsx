import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowLeft, Download, Loader2, RefreshCw } from 'lucide-react';
import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { useAuth } from '../../context/AuthContext';
import { usePatientNameMap } from '../../hooks/usePatientNameMap';
import { useAuthenticatedImage } from '../../hooks/useAuthenticatedImage';
import {
  ApiError,
  apiBlob,
  getBackendReport,
  retryBackendReport,
} from '../../services/apiClient';

export function PdfReportPreviewPage() {
  const { reportId = '' } = useParams();
  const { user } = useAuth();
  const { getPatientDisplay } = usePatientNameMap();
  const queryClient = useQueryClient();
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const reportQuery = useQuery({
    queryKey: ['report', user?.id, reportId],
    queryFn: ({ signal }) => getBackendReport(reportId, signal),
    enabled: Boolean(user?.id && reportId),
    retry: (count, err) => !(err instanceof ApiError && err.status === 404) && count < 2,
  });

  const report = reportQuery.data;
  const pdfBlobState = useAuthenticatedImage(
    report?.status === 'ready' ? report.pdf_url : null,
  );

  const retryMutation = useMutation({
    mutationFn: () => retryBackendReport(reportId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['report', user?.id, reportId] });
      void queryClient.invalidateQueries({ queryKey: ['reports'] });
    },
  });

  const handleDownload = async () => {
    if (!report) return;
    try {
      setDownloadError(null);
      const { blob } = await apiBlob(report.pdf_url);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${report.report_id}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(err instanceof ApiError ? err.detail : 'Failed to download PDF.');
    }
  };

  if (reportQuery.isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Reports', to: '/reports' }, { label: reportId }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading report {reportId}...</span>
        </div>
      </AppShell>
    );
  }

  if (!report || reportQuery.isError) {
    return (
      <RecordNotFoundState
        recordType="Report"
        recordId={reportId || 'Unknown'}
        backTo="/reports"
        backLabel="Return to Report Center"
      />
    );
  }

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: 'Reports', to: '/reports' },
        { label: report.report_id },
      ]}
    >
      <div className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-wrap items-center justify-between gap-sm">
        <div className="flex items-center gap-sm">
          <Link
            to="/reports"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            Back to Reports
          </Link>
          <span className="font-mono text-mono-sm text-on-surface-variant">
            {report.report_id} · Analysis {report.analysis_id}
            {report.patient_id ? ` · ${getPatientDisplay(report.patient_id)} (${report.patient_id})` : ''}
          </span>
        </div>

        <div className="flex items-center gap-xs">
          <button
            type="button"
            disabled={retryMutation.isPending}
            onClick={() => retryMutation.mutate()}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
          >
            <RefreshCw className="w-4 h-4" aria-hidden="true" />
            {retryMutation.isPending ? 'Regenerating...' : 'Regenerate'}
          </button>
          {report.status === 'ready' && (
            <button
              type="button"
              onClick={() => void handleDownload()}
              className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              <Download className="w-4 h-4" aria-hidden="true" />
              Download A4 PDF
            </button>
          )}
        </div>
      </div>

      {downloadError && (
        <div className="p-sm rounded-sm bg-error-container text-on-error-container text-body-sm">
          {downloadError}
        </div>
      )}

      {report.status === 'failed' ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container space-y-xs">
          <h1 className="font-title text-title-lg">Report Generation Failed</h1>
          <p className="font-body text-body-sm">{report.error || 'PDF generation failed.'}</p>
        </div>
      ) : pdfBlobState.loading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Fetching authenticated PDF from private storage...</span>
        </div>
      ) : pdfBlobState.error || !pdfBlobState.objectUrl ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container">
          {pdfBlobState.error || 'Unable to load PDF preview.'}
        </div>
      ) : (
        <div className="bg-surface-card border border-outline rounded-md overflow-hidden shadow-sm h-[78vh]">
          <iframe
            src={pdfBlobState.objectUrl}
            title={`PDF Report ${report.report_id}`}
            className="w-full h-full border-0"
          />
        </div>
      )}
    </AppShell>
  );
}
