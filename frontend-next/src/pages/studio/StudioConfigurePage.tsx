import { useMutation, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, ArrowLeft, Layers, Loader2, Play, Zap } from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useAuth } from '../../context/AuthContext';
import { useStudio } from '../../context/StudioContext';
import { ApiError, submitAnalysis } from '../../services/apiClient';
import type { AnalysisJobResponse, AnalysisMode } from '../../types/radiology';

export function StudioConfigurePage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const {
    upload,
    linkageMode,
    selectedPatientId,
    config,
    setConfig,
    setActiveJobId,
  } = useStudio();

  const selectedMode: 'quick' | 'deep' = config.mode === 'deep' ? 'deep' : 'quick';

  const selectMode = (mode: AnalysisMode) => {
    if (mode === 'deep') {
      setConfig((prev) => ({
        ...prev,
        mode: 'deep',
        model_ids: ['resnet18', 'densenet121', 'vgg16', 'davit_tiny'],
        primary_model_id: 'davit_tiny',
        explanations: ['gradcam', 'gradcam_plus', 'lime', 'shap'],
        run_segmentation: true,
        save_artifacts: true,
        compute_attribution_proxy: true,
      }));
    } else {
      setConfig((prev) => ({
        ...prev,
        mode: 'quick',
        model_ids: ['davit_tiny'],
        primary_model_id: 'davit_tiny',
        explanations: ['gradcam'],
        run_segmentation: false,
        save_artifacts: true,
        compute_attribution_proxy: false,
      }));
    }
  };

  const submitMutation = useMutation({
    mutationFn: () =>
      submitAnalysis({
        upload_id: upload.uploadId as string,
        patient_id: linkageMode === 'existing' ? selectedPatientId : null,
        mode: selectedMode,
        model_ids:
          selectedMode === 'deep'
            ? ['resnet18', 'densenet121', 'vgg16', 'davit_tiny']
            : ['davit_tiny'],
        primary_model_id: 'davit_tiny',
        explanations:
          selectedMode === 'deep'
            ? ['gradcam', 'gradcam_plus', 'lime', 'shap']
            : ['gradcam'],
        run_segmentation: selectedMode === 'deep',
        use_lung_focused_input: false,
        target_class_index: null,
        save_artifacts: true,
        compute_attribution_proxy: selectedMode === 'deep',
        attribution_proxy_threshold: 0.5,
      }),
    onSuccess: (job: AnalysisJobResponse) => {
      setActiveJobId(job.analysis_id);
      queryClient.setQueryData(['analysis', user?.id, job.analysis_id], job);
      void queryClient.invalidateQueries({ queryKey: ['analyses', user?.id] });
      navigate(`/studio/processing?jobId=${encodeURIComponent(job.analysis_id)}`);
    },
  });

  const isApproved =
    Boolean(upload.sha256) &&
    upload.reviewedSha256 === upload.sha256 &&
    (upload.reviewStatus === 'approved' ||
      (upload.reviewStatus === 'auto_accepted' &&
        upload.validationSource === 'auto_policy' &&
        Boolean(upload.validationMethod) &&
        Boolean(upload.validationPolicyVersion)));
  const canStart = Boolean(upload.uploadId) && isApproved && !submitMutation.isPending;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'X-ray Analysis', to: '/studio/upload' },
        { label: 'Analysis Type' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Choose Analysis Type</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Step 2 of 4: Select Quick Analysis for a fast preliminary check or Deep Analysis for a comprehensive multi-model assessment.
          </p>
        </div>
        <StudioStepper currentStep={2} />
      </div>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-lg" role="radiogroup" aria-label="Analysis type">
        <button
          type="button"
          role="radio"
          aria-checked={selectedMode === 'quick'}
          onClick={() => selectMode('quick')}
          className={`text-left rounded-md p-lg flex flex-col gap-sm transition-colors ${
            selectedMode === 'quick'
              ? 'bg-primary-container/30 border-2 border-primary shadow-sm'
              : 'bg-surface-card border border-outline hover:border-primary'
          }`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-xs">
              <Zap className="w-5 h-5 text-primary" aria-hidden="true" />
              <h2 className="font-title text-title-lg text-on-surface">Quick Analysis</h2>
            </div>
            <span className="font-label text-label-md px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant">
              Fast Preliminary Check
            </span>
          </div>
          <p className="font-body text-body-sm text-on-surface-variant">
            Provides a rapid AI-assisted pneumonia screening using the primary classifier and a Grad-CAM visual explanation.
          </p>
          <ul className="list-disc pl-md text-body-sm text-on-surface-variant space-y-micro">
            <li>Primary AI assessment &amp; class scores</li>
            <li>Primary Grad-CAM visual explanation</li>
          </ul>
        </button>

        <button
          type="button"
          role="radio"
          aria-checked={selectedMode === 'deep'}
          onClick={() => selectMode('deep')}
          className={`text-left rounded-md p-lg flex flex-col gap-sm transition-colors ${
            selectedMode === 'deep'
              ? 'bg-primary-container/30 border-2 border-primary shadow-sm'
              : 'bg-surface-card border border-outline hover:border-primary'
          }`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-xs">
              <Layers className="w-5 h-5 text-primary" aria-hidden="true" />
              <h2 className="font-title text-title-lg text-on-surface">Deep Analysis</h2>
            </div>
            <span className="font-label text-label-md px-xs py-micro rounded-full bg-primary-container text-on-primary-container">
              Comprehensive
            </span>
          </div>
          <p className="font-body text-body-sm text-on-surface-variant">
            Runs all four AI classifiers, generates all sixteen visual explanation combinations, segments anatomical lung regions, and prepares comprehensive report data.
          </p>
          <ul className="list-disc pl-md text-body-sm text-on-surface-variant space-y-micro">
            <li>All 4 AI models &amp; side-by-side comparison</li>
            <li>All 16 visual explanations (Grad-CAM, Grad-CAM++, LIME, SHAP)</li>
            <li>Anatomical lung segmentation &amp; AI attention coverage</li>
          </ul>
        </button>
      </section>

      {!isApproved && upload.uploadId && (
        <div className="p-sm rounded-sm bg-warning-container/40 border border-warning/40 text-on-surface text-body-sm flex items-center gap-xs">
          <AlertCircle className="w-4 h-4 shrink-0 text-warning" aria-hidden="true" />
          <span>
            This image requires confirmation in Step 1 before analysis can start.
          </span>
        </div>
      )}

      {submitMutation.isError && (
        <div className="p-sm rounded-sm bg-error-container text-on-error-container text-body-sm flex items-center gap-xs">
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>
            {submitMutation.error instanceof ApiError
              ? submitMutation.error.detail
              : 'Unable to start analysis.'}
          </span>
        </div>
      )}

      <div className="flex items-center justify-between gap-sm pt-sm border-t border-outline">
        <Link
          to="/studio/upload"
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
        >
          <ArrowLeft className="w-4 h-4" aria-hidden="true" />
          <span>Back</span>
        </Link>
        <button
          type="button"
          disabled={!canStart}
          onClick={() => submitMutation.mutate()}
          className={`inline-flex items-center gap-xs min-h-10 px-lg py-xs rounded-sm font-label text-label-lg transition-colors ${
            canStart
              ? 'bg-primary text-on-primary hover:bg-primary-hover'
              : 'bg-surface-muted text-text-muted cursor-not-allowed'
          }`}
        >
          {submitMutation.isPending ? (
            <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
          ) : (
            <Play className="w-4 h-4" aria-hidden="true" />
          )}
          <span>{submitMutation.isPending ? 'Starting...' : 'Start Analysis'}</span>
        </button>
      </div>
    </AppShell>
  );
}
