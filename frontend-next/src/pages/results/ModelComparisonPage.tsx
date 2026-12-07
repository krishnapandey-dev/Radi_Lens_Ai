import { useParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import type { ModelPrediction } from '../../types/radiology';

export function ModelComparisonPage() {
  const { analysisId = '' } = useParams();
  const { analyses } = useStudio();
  const analysis = analysisId ? analyses[analysisId] : undefined;

  if (!analysis) {
    return (
      <RecordNotFoundState
        recordType="Analysis"
        recordId={analysisId || 'Unknown'}
        backTo="/history"
        backLabel="Return to Analysis History"
      />
    );
  }
  const predictions = Object.values(analysis.predictions).filter(
    (p): p is ModelPrediction => Boolean(p)
  );

  const chartData = predictions.map((p) => ({
    model: p.model_id,
    score: p.pneumonia_probability ?? 0,
    predicted: p.predicted_class ?? 'NORMAL',
  }));

  const pneuVotes = predictions.filter((p) => p.predicted_class === 'PNEUMONIA').length;
  const normVotes = predictions.filter((p) => p.predicted_class === 'NORMAL').length;
  const minScore = predictions.length > 0 ? Math.min(...predictions.map((p) => p.pneumonia_probability ?? 0)) : 0;
  const maxScore = predictions.length > 0 ? Math.max(...predictions.map((p) => p.pneumonia_probability ?? 0)) : 0;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: analysis.request_id, to: `/results/${analysis.request_id}` },
        { label: 'Model Comparison' },
      ]}
    >
      <div>
        <h1 className="font-headline text-headline-lg text-on-surface">Multi-Model Comparison</h1>
        <p className="font-body text-body-sm text-on-surface-variant">
          Compare raw classifier outputs across up to four architectures (Illustrative Demo Data). Majority agreement is an analytical observation, not clinical consensus.
        </p>
      </div>

      <ResultsSubNav analysisId={analysis.request_id} />

      <section className="grid grid-cols-1 sm:grid-cols-3 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Model Agreement</span>
          <span className="font-title text-title-lg text-on-surface">
            {predictions.length <= 1
              ? 'Single-Model Run'
              : pneuVotes === 0 || normVotes === 0
                ? 'Unanimous Agreement'
                : 'Partial Disagreement'}
          </span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro tabular-nums">
            {pneuVotes} PNEUMONIA · {normVotes} NORMAL ({predictions.length} model{predictions.length === 1 ? '' : 's'})
          </p>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Pneumonia Score Range</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {minScore.toFixed(3)} – {maxScore.toFixed(3)}
          </span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro">
            Raw softmax probability spread across models
          </p>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Note on Consensus</span>
          <span className="font-title text-title-md text-on-surface">No Weighted Ensemble</span>
          <p className="font-body text-body-sm text-on-surface-variant mt-micro">
            Raw model outputs only; no unverified ensemble accuracy claimed.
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
              <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 12, fill: '#64748B' }} />
              <YAxis type="category" dataKey="model" tick={{ fontSize: 12, fill: '#0F172A' }} width={90} />
              <Tooltip contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }} />
              <Bar dataKey="score" name="P(PNEUMONIA)" radius={[0, 4, 4, 0]} maxBarSize={26}>
                {chartData.map((entry) => (
                  <Cell key={entry.model} fill={entry.predicted === 'PNEUMONIA' ? '#DC2626' : '#0D9488'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead className="bg-surface-muted border-b border-outline">
              <tr>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Model</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Predicted Class</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Pneumonia Score</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Normal Score</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Threshold</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Latency</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Input Used</th>
                <th scope="col" className="px-md py-sm font-label text-label-md text-on-surface-variant">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline font-body text-body-sm">
              {predictions.map((pred) => (
                <tr key={pred.model_id}>
                  <td className="px-md py-sm font-mono text-mono-sm text-on-surface">{pred.model_id}</td>
                  <td className="px-md py-sm">
                    <span
                      className={`px-xs py-micro rounded-full font-label text-label-md ${
                        pred.predicted_class === 'PNEUMONIA'
                          ? 'bg-error-container text-on-error-container'
                          : 'bg-success-container text-on-success-container'
                      }`}
                    >
                      {pred.predicted_class}
                    </span>
                  </td>
                  <td className="px-md py-sm tabular-nums">{pred.pneumonia_probability?.toFixed(3)}</td>
                  <td className="px-md py-sm tabular-nums">{pred.normal_probability?.toFixed(3)}</td>
                  <td className="px-md py-sm tabular-nums">{pred.applied_threshold?.toFixed(2) ?? '0.50'}</td>
                  <td className="px-md py-sm tabular-nums">{pred.latency_ms ?? 0} ms</td>
                  <td className="px-md py-sm capitalize">{pred.actual_input_used.replace('_', ' ')}</td>
                  <td className="px-md py-sm">
                    <StatusBadge tone="success" label="Completed" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </AppShell>
  );
}
