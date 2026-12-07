import { AlertTriangle, CheckCircle2, Loader2, MinusCircle, XCircle } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { AuthenticatedArtifactImage } from '../../components/imaging/AuthenticatedArtifactImage';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAnalysisWithArtifacts } from '../../hooks/useAnalysisQuery';

export function LungSegmentationPage() {
  const { analysisId = '' } = useParams();
  const { job, result, artifacts, isLoading, error } = useAnalysisWithArtifacts(analysisId);

  if (isLoading) {
    return (
      <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Lung Segmentation' }]}>
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading segmentation results for {analysisId}...</span>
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

  const seg = result.segmentation;
  const segStatus = seg?.status ?? 'skipped';
  const quality = seg?.quality ?? null;

  const statusTone: Record<string, 'success' | 'warning' | 'error' | 'neutral'> = {
    success: 'success',
    degraded: 'warning',
    failed: 'error',
    skipped: 'neutral',
  };

  const statusIcon =
    segStatus === 'success'
      ? CheckCircle2
      : segStatus === 'degraded'
        ? AlertTriangle
        : segStatus === 'failed'
          ? XCircle
          : MinusCircle;

  const overlayArt = artifacts.find((a) => a.kind === 'segmentation_overlay');
  const combinedArt = artifacts.find((a) => a.kind === 'segmentation_combined_mask');
  const leftArt = artifacts.find((a) => a.kind === 'segmentation_left_mask');
  const rightArt = artifacts.find((a) => a.kind === 'segmentation_right_mask');

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: job.analysis_id, to: `/results/${job.analysis_id}` },
        { label: 'Lung Segmentation' },
      ]}
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Lung Segmentation</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Anatomical lung field masks and quality indicators returned by the backend. Segmented lungs are anatomical regions, not segmented pneumonia lesions.
          </p>
        </div>
        <StatusBadge
          tone={statusTone[segStatus] ?? 'neutral'}
          label={segStatus.toUpperCase()}
          icon={statusIcon}
        />
      </div>

      <ResultsSubNav analysisId={job.analysis_id} />

      {seg?.error && (
        <div className="p-md rounded-sm bg-error-container/60 border border-error/30 text-on-error-container text-body-sm">
          <span className="font-semibold">Segmentation Error: </span>
          {seg.error}
        </div>
      )}

      {quality?.warnings && quality.warnings.length > 0 && (
        <div className="p-md rounded-sm bg-warning-container/60 border border-warning/30 text-on-warning-container text-body-sm space-y-micro">
          <span className="font-semibold block">Mask Quality Warnings</span>
          {quality.warnings.map((w, idx) => (
            <p key={idx}>{w}</p>
          ))}
        </div>
      )}

      <section className="grid grid-cols-1 sm:grid-cols-4 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Combined Lung Coverage</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {quality ? `${(quality.combined_lung_coverage * 100).toFixed(1)}%` : 'N/A'}
          </span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Left / Right Coverage</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {quality
              ? `${(quality.left_lung_coverage * 100).toFixed(1)}% / ${(quality.right_lung_coverage * 100).toFixed(1)}%`
              : 'N/A'}
          </span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Plausible Geometry</span>
          <span className="font-title text-title-lg text-on-surface">
            {quality ? (quality.plausible_geometry ? 'Yes' : 'Degraded') : 'N/A'}
          </span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Latency</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {seg?.latency_ms !== null && seg?.latency_ms !== undefined ? `${seg.latency_ms.toFixed(1)} ms` : '—'}
          </span>
        </article>
      </section>

      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
        {[
          { title: 'Segmentation Overlay', art: overlayArt },
          { title: 'Combined Lung Mask', art: combinedArt },
          { title: 'Left Lung Mask', art: leftArt },
          { title: 'Right Lung Mask', art: rightArt },
        ].map((panel) => (
          <article
            key={panel.title}
            className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-sm"
          >
            <h2 className="font-title text-title-md text-on-surface">{panel.title}</h2>
            <div className="aspect-square rounded-sm bg-viewer-canvas border border-outline overflow-hidden">
              <AuthenticatedArtifactImage
                url={panel.art?.url}
                alt={panel.title}
                emptyLabel={segStatus === 'skipped' ? 'Segmentation skipped' : 'Artifact not saved'}
              />
            </div>
          </article>
        ))}
      </section>
    </AppShell>
  );
}
