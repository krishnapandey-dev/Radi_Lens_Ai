import { AlertTriangle, CheckCircle2, MinusCircle, XCircle } from 'lucide-react';
import { useState } from 'react';
import { useParams } from 'react-router-dom';
import { ChestRadiographGraphic } from '../../components/imaging/XaiViewport';
import { AppShell } from '../../components/ui/AppShell';
import { RecordNotFoundState } from '../../components/ui/RecordNotFoundState';
import { ResultsSubNav } from '../../components/ui/ResultsSubNav';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

type SegState = 'success' | 'degraded' | 'failed' | 'skipped';

export function LungSegmentationPage() {
  const { analysisId = '' } = useParams();
  const { analyses } = useStudio();
  const analysis = analysisId ? analyses[analysisId] : undefined;
  const initialState: SegState = analysis?.segmentation?.status ?? 'success';
  const [segState, setSegState] = useState<SegState>(initialState);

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

  const metaMap: Record<
    SegState,
    { label: string; tone: 'success' | 'warning' | 'error' | 'neutral'; quality: string; coverage: string; latency: string; alert?: { title: string; desc: string } }
  > = {
    success: {
      label: 'Success',
      tone: 'success',
      quality: '0.94 (Plausible)',
      coverage: `${((analysis.segmentation?.quality?.combined_lung_coverage ?? 0.418) * 100).toFixed(1)}% of image`,
      latency: `${analysis.segmentation?.latency_ms ?? 142} ms`,
    },
    degraded: {
      label: 'Degraded',
      tone: 'warning',
      quality: '0.58 (Low)',
      coverage: '29.0% of image',
      latency: '155 ms',
      alert: {
        title: 'Degraded Segmentation Mask',
        desc: 'Mask quality or lung overlap is outside provisional technical bounds. Lung-focused classification and attribution coverage proxy may be unreliable.',
      },
    },
    failed: {
      label: 'Failed',
      tone: 'error',
      quality: 'Unavailable',
      coverage: '0.0%',
      latency: '92 ms',
      alert: {
        title: 'Segmentation Stage Failed',
        desc: 'PSPNet lung segmentation failed on this input. Diagnostic classification remains isolated when original-image mode is used.',
      },
    },
    skipped: {
      label: 'Skipped',
      tone: 'neutral',
      quality: 'Not Run',
      coverage: 'Not Run',
      latency: '—',
      alert: {
        title: 'Segmentation Skipped',
        desc: 'Lung segmentation was disabled in the analysis configuration.',
      },
    },
  };

  const current = metaMap[segState];

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: analysis.request_id, to: `/results/${analysis.request_id}` },
        { label: 'Lung Segmentation' },
      ]}
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Lung Segmentation</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Anatomical lung field masks and coverage metrics (Demo). Segmented lungs are anatomical regions, not segmented pneumonia lesions.
          </p>
        </div>
        <div className="inline-flex rounded-sm border border-outline bg-surface-card p-micro self-start" role="tablist" aria-label="Segmentation status">
          {(['success', 'degraded', 'failed', 'skipped'] as SegState[]).map((s) => (
            <button
              key={s}
              type="button"
              role="tab"
              aria-selected={segState === s}
              onClick={() => setSegState(s)}
              className={`px-sm py-micro rounded-xs font-label text-label-md capitalize ${
                segState === s
                  ? 'bg-primary text-on-primary'
                  : 'text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      <ResultsSubNav analysisId={analysis.request_id} />

      <section className="grid grid-cols-2 lg:grid-cols-4 gap-sm">
        <div className="bg-surface-card border border-outline rounded-sm p-md">
          <span className="font-label text-label-md text-text-muted block">Segmentation Status</span>
          <div className="mt-micro">
            <StatusBadge
              tone={current.tone}
              label={current.label}
              icon={
                segState === 'success'
                  ? CheckCircle2
                  : segState === 'degraded'
                    ? AlertTriangle
                    : segState === 'failed'
                      ? XCircle
                      : MinusCircle
              }
            />
          </div>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-md">
          <span className="font-label text-label-md text-text-muted block">Mask Quality</span>
          <span className="font-title text-title-md text-on-surface tabular-nums">{current.quality}</span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-md">
          <span className="font-label text-label-md text-text-muted block">Lung Coverage</span>
          <span className="font-title text-title-md text-on-surface tabular-nums">{current.coverage}</span>
        </div>
        <div className="bg-surface-card border border-outline rounded-sm p-md">
          <span className="font-label text-label-md text-text-muted block">Segmentation Latency</span>
          <span className="font-title text-title-md text-on-surface tabular-nums">{current.latency}</span>
        </div>
      </section>

      {current.alert && (
        <div
          className={`p-md rounded-sm border flex items-start gap-xs ${
            segState === 'failed'
              ? 'bg-error-container text-on-error-container border-error/30'
              : segState === 'degraded'
                ? 'bg-warning-container text-on-warning-container border-warning/30'
                : 'bg-surface-muted text-on-surface border-outline'
          }`}
          role="status"
        >
          <AlertTriangle className="w-5 h-5 mt-micro shrink-0" aria-hidden="true" />
          <div>
            <span className="font-title text-title-md block">{current.alert.title}</span>
            <p className="font-body text-body-sm">{current.alert.desc}</p>
          </div>
        </div>
      )}

      {/* Mask Views Grid */}
      {segState !== 'failed' && segState !== 'skipped' && (
        <section className="grid grid-cols-1 md:grid-cols-3 gap-md">
          <article className="bg-viewer-canvas text-on-viewer-canvas rounded-md p-md border border-outline-strong flex flex-col gap-xs">
            <span className="font-label text-label-md text-outline-strong">Original Chest X-Ray</span>
            <div className="aspect-square rounded-sm overflow-hidden bg-viewer-canvas">
              {analysis.image_preview_url ? (
                <img src={analysis.image_preview_url} alt="Original chest radiograph" className="w-full h-full object-contain" />
              ) : (
                <ChestRadiographGraphic />
              )}
            </div>
            <span className="font-body text-body-sm text-outline-strong tabular-nums">
              {analysis.validation.encoded_width ?? 2048} × {analysis.validation.encoded_height ?? 2048} px · Unmasked input
            </span>
          </article>

          <article className="bg-viewer-canvas text-on-viewer-canvas rounded-md p-md border border-outline-strong flex flex-col gap-xs">
            <span className="font-label text-label-md text-primary-container">Combined Lung Mask Overlay</span>
            <div className="relative aspect-square rounded-sm overflow-hidden bg-viewer-canvas">
              <ChestRadiographGraphic />
              <svg viewBox="0 0 256 256" className="absolute inset-0 w-full h-full" aria-hidden="true">
                <path
                  d="M118 54 C96 56, 62 84, 56 134 C52 168, 58 192, 82 198 C98 202, 114 188, 118 168 Z"
                  fill="#0369A1"
                  fillOpacity="0.4"
                  stroke="#38BDF8"
                  strokeWidth="2"
                />
                <path
                  d="M138 54 C160 56, 194 84, 200 134 C204 168, 198 192, 174 198 C158 202, 142 188, 138 168 Z"
                  fill="#0369A1"
                  fillOpacity="0.4"
                  stroke="#38BDF8"
                  strokeWidth="2"
                />
              </svg>
            </div>
            <span className="font-body text-body-sm text-outline-strong">
              PSPNet anatomical lung mask (Demo)
            </span>
          </article>

          <article className="bg-viewer-canvas text-on-viewer-canvas rounded-md p-md border border-outline-strong flex flex-col gap-xs">
            <span className="font-label text-label-md text-success-container">Separated Left &amp; Right Masks</span>
            <div className="relative aspect-square rounded-sm overflow-hidden bg-viewer-canvas">
              <ChestRadiographGraphic lungFocused />
              <svg viewBox="0 0 256 256" className="absolute inset-0 w-full h-full" aria-hidden="true">
                <path
                  d="M118 54 C96 56, 62 84, 56 134 C52 168, 58 192, 82 198 C98 202, 114 188, 118 168 Z"
                  fill="#0D9488"
                  fillOpacity="0.42"
                  stroke="#2DD4BF"
                  strokeWidth="2"
                />
                <path
                  d="M138 54 C160 56, 194 84, 200 134 C204 168, 198 192, 174 198 C158 202, 142 188, 138 168 Z"
                  fill="#0369A1"
                  fillOpacity="0.42"
                  stroke="#38BDF8"
                  strokeWidth="2"
                />
              </svg>
            </div>
            <span className="font-body text-body-sm text-outline-strong tabular-nums">
              Right (Teal) 20.4% · Left (Blue) 21.4%
            </span>
          </article>
        </section>
      )}
    </AppShell>
  );
}
