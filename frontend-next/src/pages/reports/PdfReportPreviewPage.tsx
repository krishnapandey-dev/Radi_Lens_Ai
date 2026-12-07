import { ArrowLeft, Printer } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { LogoMark } from '../../components/ui/LogoMark';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { useStudio } from '../../context/StudioContext';

export function PdfReportPreviewPage() {
  const { reportId = '' } = useParams();
  const { reports, analyses } = useStudio();

  const report = reports.find((r) => r.id === reportId);
  const analysis = report ? analyses[report.analysisId] : undefined;

  if (!report || !analysis) {
    return (
      <RecordNotFoundState
        recordType="Report"
        recordId={reportId || 'Unknown'}
        backTo="/reports"
        backLabel="Return to Report Center"
      />
    );
  }

  const predictions = Object.values(analysis?.predictions ?? {}).filter(Boolean);
  const firstExplanation = analysis?.explanations[0];
  const lungCoverage = analysis?.segmentation?.quality?.combined_lung_coverage;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: 'Reports', to: '/reports' },
        { label: report?.id ?? reportId ?? 'Preview' },
      ]}
    >
      {/* Print-hidden Control Bar */}
      <div className="print:hidden bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-wrap items-center justify-between gap-sm">
        <div className="flex items-center gap-sm">
          <Link
            to="/reports"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            Back to Reports
          </Link>
          <span className="font-mono text-mono-sm text-on-surface-variant">
            {report ? `${report.id} · Bound to ${report.analysisId}` : 'Simulated A4 Research Report Preview'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => window.print()}
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
        >
          <Printer className="w-4 h-4" aria-hidden="true" />
          Download PDF / Print
        </button>
      </div>

      {/* Centered A4 Sheet */}
      <article className="mx-auto w-full max-w-[794px] bg-surface-card border border-outline rounded-md shadow-md p-lg md:p-xl flex flex-col gap-lg print:border-0 print:shadow-none print:p-0">
        {/* Report Header */}
        <header className="pb-md border-b border-outline flex flex-col sm:flex-row sm:items-start justify-between gap-md">
          <div className="flex items-center gap-sm">
            <LogoMark size={36} />
            <div>
              <h1 className="font-headline text-headline-md text-on-surface">
                RadiLens Research Report
              </h1>
              <p className="font-body text-body-sm text-on-surface-variant">
                Multi-Model Chest Radiograph Inference & Explainability Summary (Demo Output)
              </p>
            </div>
          </div>

          <dl className="grid grid-cols-2 gap-x-md gap-y-micro text-body-sm font-mono text-mono-sm">
            <dt className="text-text-muted">Report ID</dt>
            <dd className="text-on-surface font-semibold">{report?.id ?? reportId ?? 'RPT-DEMO'}</dd>
            <dt className="text-text-muted">Analysis ID</dt>
            <dd className="text-on-surface">{analysis?.request_id ?? 'ANL-2026-0842'}</dd>
            <dt className="text-text-muted">Patient Scope</dt>
            <dd className="text-on-surface">{analysis?.patient_id ?? 'Standalone'}</dd>
            <dt className="text-text-muted">Timestamp</dt>
            <dd className="text-on-surface tabular-nums">
              {analysis?.timestamp_utc.replace('T', ' ').slice(0, 16) ?? '2026-12-06 14:18'} UTC
            </dd>
          </dl>
        </header>

        {/* Research Disclaimer */}
        <div className="p-sm rounded-sm bg-warning-container text-on-warning-container border border-warning/30 font-body text-body-sm">
          <strong>Research Use Only:</strong> This simulated report presents uncalibrated research model outputs and attribution maps. It is not a clinical diagnosis, medical device output, or validated severity score.
        </div>

        {/* 1. Imaging & Attribution Panels */}
        <section className="flex flex-col gap-sm">
          <h2 className="font-title text-title-md text-on-surface">
            1. Radiograph & Attribution Visuals (Simulated)
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-sm">
            <div className="border border-outline rounded-xs p-xs bg-viewer-canvas text-center">
              <div className="aspect-square flex items-center justify-center overflow-hidden rounded-xs bg-viewer-canvas">
                {analysis?.image_preview_url ? (
                  <img
                    src={analysis.image_preview_url}
                    alt="Uploaded frontal chest radiograph"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <svg viewBox="0 0 120 120" className="w-4/5 h-4/5 text-slate-400" aria-hidden="true">
                    <rect x="10" y="10" width="100" height="100" rx="8" fill="#111827" stroke="#334155" />
                    <ellipse cx="42" cy="58" rx="18" ry="30" fill="#1e293b" stroke="#64748b" />
                    <ellipse cx="78" cy="58" rx="18" ry="30" fill="#1e293b" stroke="#64748b" />
                    <rect x="57" y="24" width="6" height="68" rx="3" fill="#475569" />
                  </svg>
                )}
              </div>
              <span className="font-label text-label-md text-slate-300 block mt-micro">
                Input Radiograph
              </span>
            </div>

            <div className="border border-outline rounded-xs p-xs bg-viewer-canvas text-center">
              <div className="relative aspect-square flex items-center justify-center overflow-hidden rounded-xs bg-viewer-canvas">
                {analysis?.image_preview_url ? (
                  <img
                    src={analysis.image_preview_url}
                    alt="XAI attribution overlay"
                    className="w-full h-full object-contain opacity-80"
                  />
                ) : (
                  <svg viewBox="0 0 120 120" className="w-4/5 h-4/5" aria-hidden="true">
                    <rect x="10" y="10" width="100" height="100" rx="8" fill="#111827" stroke="#334155" />
                    <ellipse cx="42" cy="58" rx="18" ry="30" fill="#1e293b" />
                    <ellipse cx="78" cy="58" rx="18" ry="30" fill="#1e293b" />
                  </svg>
                )}
                <div
                  className="absolute inset-0 pointer-events-none"
                  style={{
                    background:
                      'radial-gradient(circle at 64% 62%, rgba(239,68,68,0.58) 0%, rgba(245,158,11,0.34) 24%, transparent 56%)',
                  }}
                />
              </div>
              <span className="font-label text-label-md text-slate-300 block mt-micro">
                {firstExplanation ? `${firstExplanation.technique.toUpperCase()} Overlay` : 'Attribution Unavailable'}
              </span>
            </div>

            <div className="border border-outline rounded-xs p-xs bg-viewer-canvas text-center">
              <div className="aspect-square flex items-center justify-center overflow-hidden rounded-xs bg-viewer-canvas">
                <svg viewBox="0 0 120 120" className="w-4/5 h-4/5" aria-hidden="true">
                  <rect x="10" y="10" width="100" height="100" rx="8" fill="#090D16" />
                  <ellipse cx="42" cy="58" rx="18" ry="30" fill="rgba(13,148,136,0.45)" stroke="#14B8A6" strokeWidth="1.5" />
                  <ellipse cx="78" cy="58" rx="18" ry="30" fill="rgba(13,148,136,0.45)" stroke="#14B8A6" strokeWidth="1.5" />
                </svg>
              </div>
              <span className="font-label text-label-md text-slate-300 block mt-micro tabular-nums">
                Lung Mask ({lungCoverage ? `${(lungCoverage * 100).toFixed(1)}% coverage` : 'N/A'})
              </span>
            </div>
          </div>
        </section>

        {/* 2. Multi-Model Outputs Table */}
        <section className="flex flex-col gap-xs">
          <h2 className="font-title text-title-md text-on-surface">
            2. Multi-Model Outputs (Raw Uncalibrated Scores)
          </h2>
          {predictions.length === 0 ? (
            <p className="font-body text-body-sm text-error">
              Diagnostic classification did not execute for this request (blocked at suitability screening).
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border border-outline border-collapse font-body text-body-sm">
                <thead className="bg-surface-muted border-b border-outline">
                  <tr>
                    <th className="px-sm py-xs font-label text-label-md">Model</th>
                    <th className="px-sm py-xs font-label text-label-md">Predicted Class</th>
                    <th className="px-sm py-xs font-label text-label-md">Pneumonia Score</th>
                    <th className="px-sm py-xs font-label text-label-md">Normal Score</th>
                    <th className="px-sm py-xs font-label text-label-md">Threshold</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-outline tabular-nums">
                  {predictions.map((pred) =>
                    pred ? (
                      <tr key={pred.model_id}>
                        <td className="px-sm py-xs font-mono text-mono-sm">{pred.model_id}</td>
                        <td className="px-sm py-xs font-semibold">{pred.predicted_class ?? '—'}</td>
                        <td className="px-sm py-xs">
                          {pred.pneumonia_probability !== null
                            ? pred.pneumonia_probability.toFixed(3)
                            : '—'}
                        </td>
                        <td className="px-sm py-xs">
                          {pred.normal_probability !== null
                            ? pred.normal_probability.toFixed(3)
                            : '—'}
                        </td>
                        <td className="px-sm py-xs">
                          {pred.applied_threshold !== null
                            ? pred.applied_threshold.toFixed(2)
                            : '0.50'}
                        </td>
                      </tr>
                    ) : null,
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* 3. Experimental Coverage Proxy & Notes */}
        <section className="grid grid-cols-1 sm:grid-cols-2 gap-md pt-sm border-t border-outline">
          <div>
            <h2 className="font-title text-title-md text-on-surface mb-micro">
              3. Experimental Coverage Proxy
            </h2>
            <p className="font-body text-body-sm text-on-surface-variant tabular-nums">
              {analysis?.severity?.status === 'success' && analysis.severity.attribution_proxy
                ? `Attribution lung coverage proxy: ${(analysis.severity.attribution_proxy.attribution_lung_coverage_fraction * 100).toFixed(1)}% (${analysis.severity.attribution_proxy.technique.toUpperCase()}). Clinical severity / RALE scoring: Not Validated.`
                : 'Experimental coverage proxy unavailable for this run. Clinical severity / RALE scoring: Not Validated.'}
            </p>
          </div>
          <div>
            <h2 className="font-title text-title-md text-on-surface mb-micro">
              4. Suitability & Screening Basis
            </h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              {analysis?.suitability
                ? `${analysis.suitability.outcome} — ${analysis.suitability.assessment_method}`
                : 'Suitability assessment metadata unavailable.'}
            </p>
          </div>
        </section>

        <footer className="pt-md border-t border-outline font-body text-body-sm text-text-muted">
          Scientific Limitations: Attribution maps explain model sensitivity and are not confirmed lesion boundaries. Numerical scores are uncalibrated model outputs (Phase 2.2 demonstration build).
        </footer>
      </article>
    </AppShell>
  );
}
