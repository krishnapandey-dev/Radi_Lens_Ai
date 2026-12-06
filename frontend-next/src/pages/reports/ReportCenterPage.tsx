import { Eye, FilePlus2, RefreshCw, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

export function ReportCenterPage() {
  const { analyses, reports, generateReportForAnalysis, retryReport, deleteReport } = useStudio();
  const analysisIds = Object.keys(analyses);
  const [selectedAnalysisId, setSelectedAnalysisId] = useState(analysisIds[0] ?? 'ANL-2026-0842');
  const [bannerMessage, setBannerMessage] = useState<string | null>(null);

  const handleGenerate = () => {
    if (!selectedAnalysisId) return;
    const created = generateReportForAnalysis(selectedAnalysisId);
    setBannerMessage(
      `Generated demonstration report ${created.id} for analysis ${selectedAnalysisId}.`,
    );
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Report Center' }]}>
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Report Center</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Structured research report previews bound to simulated and in-session analyses (demo mode).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <select
            aria-label="Select analysis for report generation"
            value={selectedAnalysisId}
            onChange={(e) => setSelectedAnalysisId(e.target.value)}
            className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface-card font-mono text-mono-sm text-on-surface"
          >
            {analysisIds.map((id) => (
              <option key={id} value={id}>
                {id} {analyses[id]?.patient_id ? `(${analyses[id].patient_id})` : '(Standalone)'}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={handleGenerate}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <FilePlus2 className="w-4 h-4" aria-hidden="true" />
            Generate Report
          </button>
        </div>
      </div>

      {bannerMessage && (
        <div
          role="status"
          className="flex items-center justify-between gap-md p-md rounded-md bg-success-container text-on-success-container border border-success/30 font-body text-body-sm"
        >
          <span>{bannerMessage}</span>
          <button
            type="button"
            onClick={() => setBannerMessage(null)}
            className="font-label text-label-md underline shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
        {reports.length === 0 ? (
          <div className="p-xl text-center flex flex-col items-center gap-sm">
            <h2 className="font-title text-title-lg text-on-surface">No generated reports</h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              Select an analysis above and click Generate Report to create a printable A4 research summary.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-outline bg-surface">
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Report ID</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Analysis ID</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Patient / Scope</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Generated (UTC)</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Status</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline font-body text-body-sm">
                {reports.map((report) => (
                  <tr key={report.id} className="hover:bg-surface-muted/40">
                    <td className="px-lg py-sm font-mono text-mono-sm font-semibold text-on-surface">
                      {report.id}
                    </td>
                    <td className="px-lg py-sm font-mono text-mono-sm">
                      <Link to={`/results/${report.analysisId}`} className="text-primary hover:underline">
                        {report.analysisId}
                      </Link>
                    </td>
                    <td className="px-lg py-sm font-mono text-mono-sm text-on-surface-variant">
                      {report.patientId ? (
                        <Link to={`/patients/${report.patientId}`} className="text-primary hover:underline">
                          {report.patientId}
                        </Link>
                      ) : (
                        'Standalone'
                      )}
                    </td>
                    <td className="px-lg py-sm font-mono text-mono-sm text-on-surface-variant tabular-nums">
                      {report.generatedAt}
                    </td>
                    <td className="px-lg py-sm">
                      <StatusBadge
                        tone={report.status === 'Ready' ? 'success' : 'error'}
                        label={report.status}
                      />
                    </td>
                    <td className="px-lg py-sm">
                      <div className="flex items-center justify-end gap-xs">
                        {report.status === 'Ready' ? (
                          <Link
                            to={`/reports/${report.id}/preview`}
                            className="inline-flex items-center gap-xs min-h-9 px-sm py-micro rounded-sm bg-primary-container text-on-primary-container hover:bg-primary/20 font-label text-label-md"
                          >
                            <Eye className="w-4 h-4" aria-hidden="true" />
                            Preview PDF
                          </Link>
                        ) : (
                          <button
                            type="button"
                            onClick={() => retryReport(report.id)}
                            className="inline-flex items-center gap-xs min-h-9 px-sm py-micro rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                          >
                            <RefreshCw className="w-4 h-4" aria-hidden="true" />
                            Retry
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => deleteReport(report.id)}
                          aria-label={`Delete ${report.id}`}
                          className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-error hover:bg-error-container"
                        >
                          <Trash2 className="w-4 h-4" aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </AppShell>
  );
}
