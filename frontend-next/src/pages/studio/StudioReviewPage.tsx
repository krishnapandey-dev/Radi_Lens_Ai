import { useQuery } from '@tanstack/react-query';
import { AlertCircle, CheckCircle2, Clock, Loader2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useAuth } from '../../context/AuthContext';
import { useStudio } from '../../context/StudioContext';
import { ApiError, fetchAnalysisJob } from '../../services/apiClient';

export function StudioReviewPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const { user } = useAuth();
  const { activeJobId, setActiveJobId } = useStudio();
  const effectiveJobId = searchParams.get('jobId') || activeJobId;
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    const urlJobId = searchParams.get('jobId');
    if (urlJobId && urlJobId !== activeJobId) {
      setActiveJobId(urlJobId);
    }
  }, [searchParams, activeJobId, setActiveJobId]);

  const jobQuery = useQuery({
    queryKey: ['analysis', user?.id, effectiveJobId],
    queryFn: ({ signal }) => fetchAnalysisJob(effectiveJobId as string, signal),
    enabled: Boolean(user?.id && effectiveJobId),
    retry: (failureCount, error) => {
      if (error instanceof ApiError && [401, 403, 404].includes(error.status)) {
        return false;
      }
      return failureCount < 2;
    },
    refetchInterval: (query) => {
      const err = query.state.error;
      if (err) {
        if (err instanceof ApiError && [401, 403, 404].includes(err.status)) {
          return false;
        }
        if (query.state.errorUpdateCount >= 8) {
          return false;
        }
        return Math.min(10000, Math.round(1500 * Math.pow(1.5, Math.min(query.state.errorUpdateCount, 4))));
      }
      const st = query.state.data?.job_status;
      if (st === 'queued' || st === 'running') {
        return 1500;
      }
      return false;
    },
  });

  const job = jobQuery.data ?? null;
  const status = job?.job_status ?? null;

  useEffect(() => {
    if (!effectiveJobId || status === 'completed' || status === 'partial_success' || status === 'failed') {
      return;
    }
    const startMs = job?.submitted_at ? Date.parse(job.submitted_at) : Date.now();
    const timer = window.setInterval(() => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - startMs) / 1000)));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [effectiveJobId, job?.submitted_at, status]);

  useEffect(() => {
    if (job && (job.job_status === 'completed' || job.job_status === 'partial_success')) {
      navigate(`/results/${job.analysis_id}`, { replace: true });
    }
  }, [job, navigate]);

  const isFatalQueryError =
    jobQuery.error instanceof ApiError && [401, 403, 404].includes(jobQuery.error.status);
  const isTerminalPollFailure =
    jobQuery.isError && (isFatalQueryError || jobQuery.errorUpdateCount >= 8);

  const pct = job?.progress_pct ?? null;
  const stageLabel = jobQuery.isError && !isTerminalPollFailure
    ? 'Temporary connection issue — retrying...'
    : !job
      ? 'Loading analysis status...'
      : status === 'queued'
        ? 'Queued for analysis'
        : status === 'completed' || status === 'partial_success'
          ? 'Completed'
          : status === 'failed'
            ? 'Failed'
            : job.progress_stage || 'Running analysis';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'X-ray Analysis', to: '/studio/upload' },
        { label: 'Analysis in Progress' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Analysis in Progress</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Step 3 of 4: Your chest X-ray is being analyzed. Results will open automatically when ready.
          </p>
        </div>
        <StudioStepper currentStep={3} />
      </div>

      {!effectiveJobId ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl text-center space-y-sm">
          <p className="font-body text-body-md text-on-surface-variant">
            No active analysis found. Start a new X-ray analysis from Step 1.
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Go to Upload
          </Link>
        </div>
      ) : status === 'failed' || isTerminalPollFailure ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container space-y-sm">
          <div className="flex items-center gap-xs font-title text-title-lg">
            <AlertCircle className="w-5 h-5" aria-hidden="true" />
            <span>Analysis Could Not Complete</span>
          </div>
          <p className="font-body text-body-sm">
            {job?.error ||
              (jobQuery.error instanceof ApiError ? jobQuery.error.detail : 'An unexpected error occurred.')}
          </p>
          <Link
            to="/studio/upload"
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-md"
          >
            Try Another Image
          </Link>
        </div>
      ) : (
        <article className="bg-surface-card border border-outline rounded-md p-xl shadow-sm max-w-2xl space-y-md">
          <div className="flex items-center justify-between gap-sm">
            <div className="flex items-center gap-xs">
              <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
              <h2 className="font-title text-title-lg text-on-surface">{stageLabel}</h2>
            </div>
            <span className="font-title text-title-md text-primary tabular-nums">
              {pct !== null ? `${pct}%` : '—'}
            </span>
          </div>

          <div className="w-full h-3 bg-surface-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-primary transition-all duration-300"
              style={{ width: `${pct !== null ? Math.min(100, Math.max(0, pct)) : 0}%` }}
            />
          </div>

          <div className="grid grid-cols-3 gap-sm pt-xs text-body-sm">
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Elapsed Time</span>
              <span className="font-medium tabular-nums inline-flex items-center gap-micro">
                <Clock className="w-3.5 h-3.5 text-text-muted" aria-hidden="true" />
                {elapsedSec}s
              </span>
            </div>
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Models Completed</span>
              <span className="font-medium tabular-nums">
                {job?.models_completed ?? 0} / {job?.models_total ?? 1}
              </span>
            </div>
            <div className="p-sm rounded-sm bg-surface border border-outline">
              <span className="text-text-muted block">Visual Explanations</span>
              <span className="font-medium tabular-nums">
                {job?.explanations_completed ?? 0} / {job?.explanations_total ?? 1}
              </span>
            </div>
          </div>

          <p className="text-xs text-text-muted flex items-center gap-micro">
            <CheckCircle2 className="w-3.5 h-3.5 text-success" aria-hidden="true" />
            <span>Progress is saved on the server; you can safely refresh this page.</span>
          </p>
        </article>
      )}
    </AppShell>
  );
}
