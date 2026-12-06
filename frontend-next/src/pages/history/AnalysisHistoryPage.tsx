import { FileText, Play, RotateCcw, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import { CLASSIFIERS, XAI_METHODS } from '../../mocks/mockData';
import type { AnalysisMode, ModelId, XAITechnique } from '../../types/radiology';

type DateRangeFilter = 'all' | '7d' | '24h';
type LinkageFilter = 'all' | 'linked' | 'standalone';
type PredictionFilter = 'all' | 'PNEUMONIA' | 'NORMAL' | 'BLOCKED';

export function AnalysisHistoryPage() {
  const navigate = useNavigate();
  const {
    analyses,
    reports,
    generateReportForAnalysis,
    setConfig,
    setLinkageMode,
    setSelectedPatientId,
  } = useStudio();

  const [query, setQuery] = useState('');
  const [dateRange, setDateRange] = useState<DateRangeFilter>('all');
  const [modeFilter, setModeFilter] = useState<'all' | AnalysisMode>('all');
  const [modelFilter, setModelFilter] = useState<'all' | ModelId>('all');
  const [xaiFilter, setXaiFilter] = useState<'all' | XAITechnique>('all');
  const [predictionFilter, setPredictionFilter] = useState<PredictionFilter>('all');
  const [linkageFilter, setLinkageFilter] = useState<LinkageFilter>('all');

  const analysisList = useMemo(
    () =>
      Object.values(analyses).sort((a, b) => b.timestamp_utc.localeCompare(a.timestamp_utc)),
    [analyses],
  );

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    const nowMs = Date.now();

    return analysisList.filter((run) => {
      if (q) {
        const matchesId = run.request_id.toLowerCase().includes(q);
        const matchesPatient = (run.patient_id ?? '').toLowerCase().includes(q);
        if (!matchesId && !matchesPatient) return false;
      }

      if (dateRange !== 'all') {
        const ts = Date.parse(run.timestamp_utc);
        if (!Number.isNaN(ts)) {
          const ageHours = (nowMs - ts) / (1000 * 60 * 60);
          if (dateRange === '24h' && ageHours > 24) return false;
          if (dateRange === '7d' && ageHours > 24 * 7) return false;
        }
      }

      if (modeFilter !== 'all' && run.mode !== modeFilter) return false;

      const modelKeys = Object.keys(run.predictions) as ModelId[];
      if (modelFilter !== 'all' && !modelKeys.includes(modelFilter)) return false;

      const xaiTechs = run.explanations.map((e) => e.technique);
      if (xaiFilter !== 'all' && !xaiTechs.includes(xaiFilter)) return false;

      const preds = Object.values(run.predictions);
      const primaryPred = preds[0];
      if (predictionFilter !== 'all') {
        if (predictionFilter === 'BLOCKED') {
          if (preds.length > 0 && run.status !== 'failed') return false;
        } else if (!preds.some((p) => p?.predicted_class === predictionFilter)) {
          return false;
        }
      }

      if (linkageFilter === 'linked' && !run.patient_id) return false;
      if (linkageFilter === 'standalone' && run.patient_id) return false;

      void primaryPred;
      return true;
    });
  }, [
    analysisList,
    query,
    dateRange,
    modeFilter,
    modelFilter,
    xaiFilter,
    predictionFilter,
    linkageFilter,
  ]);

  const handleRepeatInStudio = (run: (typeof analysisList)[number]) => {
    const usedModels = (Object.keys(run.predictions) as ModelId[]).filter(Boolean);
    const usedXai = Array.from(new Set(run.explanations.map((e) => e.technique)));
    setConfig((prev) => ({
      ...prev,
      mode: run.mode,
      model_ids: usedModels.length > 0 ? usedModels : prev.model_ids,
      primary_model_id: usedModels[0] ?? prev.primary_model_id,
      explanations: usedXai.length > 0 ? usedXai : prev.explanations,
    }));
    if (run.patient_id) {
      setLinkageMode('existing');
      setSelectedPatientId(run.patient_id);
    } else {
      setLinkageMode('standalone');
    }
    navigate('/studio/configure');
  };

  const handleOpenOrGenerateReport = (analysisId: string) => {
    const existing = reports.find((r) => r.analysisId === analysisId && r.status === 'Ready');
    if (existing) {
      navigate(`/reports/${existing.id}/preview`);
      return;
    }
    const created = generateReportForAnalysis(analysisId);
    navigate(`/reports/${created.id}/preview`);
  };

  const resetFilters = () => {
    setQuery('');
    setDateRange('all');
    setModeFilter('all');
    setModelFilter('all');
    setXaiFilter('all');
    setPredictionFilter('all');
    setLinkageFilter('all');
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Analysis History' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Analysis History</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Complete audit log of simulated and in-session chest radiograph runs ({filteredRuns.length} shown).
          </p>
        </div>

        <Link
          to="/studio/upload"
          className="inline-flex items-center justify-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg self-start sm:self-center"
        >
          <Play className="w-4 h-4" aria-hidden="true" />
          New Analysis
        </Link>
      </div>

      {/* 6-Filter Bar */}
      <section className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-sm">
        <div className="flex flex-col md:flex-row gap-sm">
          <div className="relative flex-1">
            <Search
              className="w-4 h-4 text-text-muted absolute left-sm top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter by Analysis ID (ANL-…) or Patient ID (PT-…)…"
              aria-label="Search analysis history"
              className="w-full min-h-10 pl-xl pr-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none"
            />
          </div>
          <button
            type="button"
            onClick={resetFilters}
            className="inline-flex items-center justify-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md shrink-0"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
            Reset Filters
          </button>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-sm">
          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">Date Window</span>
            <select
              value={dateRange}
              onChange={(e) => setDateRange(e.target.value as DateRangeFilter)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Dates</option>
              <option value="7d">Last 7 Days</option>
              <option value="24h">Last 24 Hours</option>
            </select>
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">Mode</span>
            <select
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value as 'all' | AnalysisMode)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Modes</option>
              <option value="quick">Quick</option>
              <option value="detailed">Detailed</option>
              <option value="comparative">Comparative</option>
            </select>
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">Classifier</span>
            <select
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value as 'all' | ModelId)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Models</option>
              {CLASSIFIERS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">XAI Method</span>
            <select
              value={xaiFilter}
              onChange={(e) => setXaiFilter(e.target.value as 'all' | XAITechnique)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Methods</option>
              {XAI_METHODS.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.name}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">Prediction Class</span>
            <select
              value={predictionFilter}
              onChange={(e) => setPredictionFilter(e.target.value as PredictionFilter)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Classes</option>
              <option value="PNEUMONIA">PNEUMONIA</option>
              <option value="NORMAL">NORMAL</option>
              <option value="BLOCKED">Blocked / Failed</option>
            </select>
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-text-muted">Patient Linkage</span>
            <select
              value={linkageFilter}
              onChange={(e) => setLinkageFilter(e.target.value as LinkageFilter)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="all">All Runs</option>
              <option value="linked">Patient-Linked</option>
              <option value="standalone">Standalone</option>
            </select>
          </label>
        </div>
      </section>

      {/* Results Table */}
      <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
        {filteredRuns.length === 0 ? (
          <div className="p-xl text-center flex flex-col items-center gap-sm">
            <h2 className="font-title text-title-lg text-on-surface">No matching analysis runs</h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              Adjust your filter criteria or run a new demonstration analysis in the Studio.
            </p>
            <button
              type="button"
              onClick={resetFilters}
              className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
            >
              Clear All Filters
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-outline bg-surface">
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Analysis ID</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Timestamp</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Patient</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Mode</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Models</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">XAI</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Primary Output</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">Status</th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline font-body text-body-sm">
                {filteredRuns.map((run) => {
                  const modelIds = Object.keys(run.predictions);
                  const primaryPred = Object.values(run.predictions)[0];
                  const xaiList = Array.from(new Set(run.explanations.map((e) => e.technique)));
                  return (
                    <tr key={run.request_id} className="hover:bg-surface-muted/40">
                      <td className="px-md py-sm font-mono text-mono-sm font-semibold">
                        <Link to={`/results/${run.request_id}`} className="text-primary hover:underline">
                          {run.request_id}
                        </Link>
                      </td>
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface-variant tabular-nums">
                        {run.timestamp_utc.replace('T', ' ').slice(0, 16)}
                      </td>
                      <td className="px-md py-sm font-mono text-mono-sm">
                        {run.patient_id ? (
                          <Link to={`/patients/${run.patient_id}`} className="text-primary hover:underline">
                            {run.patient_id}
                          </Link>
                        ) : (
                          <span className="text-text-muted">Standalone</span>
                        )}
                      </td>
                      <td className="px-md py-sm capitalize text-on-surface">{run.mode}</td>
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface-variant">
                        {modelIds.length > 0 ? modelIds.join(', ') : '—'}
                      </td>
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface-variant">
                        {xaiList.length > 0 ? xaiList.join(', ') : '—'}
                      </td>
                      <td className="px-md py-sm tabular-nums">
                        {primaryPred ? (
                          <span>
                            <span className="font-semibold text-on-surface">
                              {primaryPred.predicted_class}
                            </span>{' '}
                            <span className="text-text-muted">
                              ({((primaryPred.pneumonia_probability ?? 0) * 100).toFixed(1)}%)
                            </span>
                          </span>
                        ) : (
                          <span className="text-error">Blocked</span>
                        )}
                      </td>
                      <td className="px-md py-sm">
                        <StatusBadge
                          tone={
                            run.status === 'success'
                              ? 'success'
                              : run.status === 'partial_success'
                                ? 'warning'
                                : 'error'
                          }
                          label={run.status.replace('_', ' ')}
                        />
                      </td>
                      <td className="px-md py-sm">
                        <div className="flex items-center justify-end gap-xs">
                          <Link
                            to={`/results/${run.request_id}`}
                            className="px-sm py-micro rounded-xs border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                          >
                            Results
                          </Link>
                          <button
                            type="button"
                            onClick={() => handleOpenOrGenerateReport(run.request_id)}
                            title="Open or generate PDF report"
                            className="inline-flex items-center gap-micro px-sm py-micro rounded-xs border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                          >
                            <FileText className="w-3.5 h-3.5" aria-hidden="true" />
                            Report
                          </button>
                          <button
                            type="button"
                            onClick={() => handleRepeatInStudio(run)}
                            className="px-sm py-micro rounded-xs bg-primary-container text-on-primary-container hover:bg-primary/20 font-label text-label-md"
                          >
                            Repeat
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </AppShell>
  );
}
