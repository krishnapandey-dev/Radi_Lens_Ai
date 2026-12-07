import { Loader2 } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';
import type { ModelPrediction } from '../../types/radiology';

const MODEL_DISPLAY: Record<string, string> = {
  davit_tiny: 'DaViT-Tiny',
  densenet121: 'DenseNet121',
  resnet18: 'ResNet18',
  vgg16: 'VGG16',
};

export function ModelComparisonPage() {
  const { analysisId = '' } = useParams();
  const { job, result, isLoading, error } = useAnalysisWithArtifacts(analysisId);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Model Comparison' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading model comparison for {analysisId}...</span>
        </div>
      </AppShell>
    );
  }

  if (!job || !result || error?.status === 404) {
    return (
      <RecordNotFoundState
        recordType="Analysis"
        recordId={analysisId || 'Unknown'}
        backTo="/history"
        backLabel="Return to Analysis History"
      />
    );
  }

  const predictions = Object.values(result.predictions).filter(
    (p): p is ModelPrediction => Boolean(p),
  );

  const chartData = predictions.map((p) => ({
    model: MODEL_DISPLAY[p.model_id] ?? p.model_id,
    scorePct: Number(((p.pneumonia_probability ?? 0) * 100).toFixed(1)),
    predicted: p.predicted_class ?? 'NORMAL',
  }));

  const pneuVotes = predictions.filter((p) => p.predicted_class === 'PNEUMONIA').length;
  const normVotes = predictions.filter((p) => p.predicted_class === 'NORMAL').length;
  const minScore =
    result.comparison?.pneumonia_probability_min ??
    (predictions.length > 0 ? Math.min(...predictions.map((p) => p.pneumonia_probability ?? 0)) : 0);
  const maxScore =
    result.comparison?.pneumonia_probability_max ??
    (predictions.length > 0 ? Math.max(...predictions.map((p) => p.pneumonia_probability ?? 0)) : 0);

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: job.analysis_id, to: `/results/${job.analysis_id}` },
        { label: 'Model Comparison' },
      ]}
    >
      <div>
        <h1 className="font-headline text-headline-lg text-on-surface">Multi-Model Comparison</h1>
        <p className="font-body text-body-sm text-on-surface-variant">
          Compare raw classifier outputs returned by the backend. Majority agreement is an analytical observation, not clinical consensus.
        </p>
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

      <section className="grid grid-cols-1 sm:grid-cols-3 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Model Agreement</span>
          <span className="font-title text-title-lg text-on-surface">
            {predictions.length <= 1
              ? 'Single-Model Run'
              : result.comparison?.unanimous_agreement
                ? 'Unanimous Agreement'
                : pneuVotes === normVotes && pneuVotes > 0
                  ? '2–2 Model Split'
                  : 'Partial Disagreement'}
          </span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro tabular-nums">
            {pneuVotes} PNEUMONIA · {normVotes} NORMAL ({predictions.length} model
            {predictions.length === 1 ? '' : 's'})
          </p>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Pneumonia Score Range</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {(minScore * 100).toFixed(1)}% – {(maxScore * 100).toFixed(1)}%
          </span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro">
            Raw softmax probability spread across models
          </p>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Note on Consensus</span>
          <span className="font-title text-title-md text-on-surface">No Weighted Ensemble</span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro">
            {result.comparison?.note || 'Raw model outputs only; no unverified ensemble accuracy claimed.'}
          </p>
        </article>
      </section>

      <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
        <h2 className="font-title text-title-lg text-on-surface">
          Pneumonia Score Comparison (Raw Model Outputs)
        </h2>
        <div className="h-52 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 24, left: 24, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
              <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#64748B' }} />
              <YAxis type="category" dataKey="model" tick={{ fontSize: 12, fill: '#0F172A' }} width={100} />
              <Tooltip
                formatter={(val) => [`${val}%`, 'Pneumonia Score']}
                contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }}
              />
              <Bar dataKey="scorePct" name="Pneumonia Score" radius={[0, 4, 4, 0]} maxBarSize={26}>
                {chartData.map((entry) => (
                  <Cell
                    key={entry.model}
                    fill={entry.predicted === 'PNEUMONIA' ? '#DC2626' : '#0369A1'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-outline bg-surface font-label text-label-md text-text-muted">
              <th className="py-sm px-md">Model ID</th>
              <th className="py-sm px-md">Architecture</th>
              <th className="py-sm px-md">Predicted Class</th>
              <th className="py-sm px-md">P(PNEUMONIA)</th>
              <th className="py-sm px-md">P(NORMAL)</th>
              <th className="py-sm px-md">Threshold</th>
              <th className="py-sm px-md">Latency</th>
              <th className="py-sm px-md">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-outline font-body text-body-sm">
            {predictions.map((p) => (
              <tr key={p.model_id} className="hover:bg-surface-muted/40">
                <td className="py-sm px-md font-mono text-mono-sm text-on-surface">{p.model_id}</td>
                <td className="py-sm px-md text-on-surface">{p.architecture}</td>
                <td className="py-sm px-md">
                  <StatusBadge
                    tone={p.predicted_class === 'PNEUMONIA' ? 'error' : 'success'}
                    label={p.predicted_class ?? 'Unavailable'}
                  />
                </td>
                <td className="py-sm px-md tabular-nums font-medium text-on-surface">
                  {p.pneumonia_probability?.toFixed(3) ?? 'N/A'}
                </td>
                <td className="py-sm px-md tabular-nums text-on-surface-variant">
                  {p.normal_probability?.toFixed(3) ?? 'N/A'}
                </td>
                <td className="py-sm px-md tabular-nums text-on-surface-variant">
                  {p.applied_threshold?.toFixed(2) ?? '0.50'}
                </td>
                <td className="py-sm px-md tabular-nums text-on-surface-variant">
                  {p.latency_ms?.toFixed(1) ?? 0} ms
                </td>
                <td className="py-sm px-md">
                  <StatusBadge
                    tone={p.status === 'success' ? 'success' : 'error'}
                    label={p.status}
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </AppShell>
  );
}
