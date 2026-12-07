import { useQuery } from '@tanstack/react-query';
import { AlertCircle, ArrowRight, ChevronDown } from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StudioStepper } from '../../components/ui/StudioStepper';
import { useStudio } from '../../context/StudioContext';
import { CLASSIFIERS, ENGINE_LIMITS, XAI_METHODS } from '../../mocks/mockData';
import { validateAnalysisRequest, validateStudioPrerequisites } from '../../services/analysisService';
import { fetchCapabilities, fetchModels } from '../../services/apiClient';
import type { AnalysisMode } from '../../types/radiology';

const MODE_CARDS: Array<{
  id: AnalysisMode;
  title: string;
  badge: string;
  desc: string;
}> = [
  {
    id: 'quick',
    title: 'Quick Analysis',
    badge: '1 model',
    desc: 'Single classifier, optional Grad-CAM, optional lung segmentation. No attribution coverage proxy.',
  },
  {
    id: 'detailed',
    title: 'Detailed Analysis',
    badge: '1 model · Multi-XAI',
    desc: 'Single classifier with selectable XAI methods, optional segmentation, and optional experimental coverage proxy.',
  },
  {
    id: 'comparative',
    title: 'Comparative Analysis',
    badge: '2–4 models',
    desc: 'Up to 4 classifiers side by side with agreement metrics, per-model results, and comparative XAI.',
  },
];

export function StudioConfigurePage() {
  const navigate = useNavigate();
  const {
    upload,
    linkageMode,
    selectedPatientId,
    newPatientAlias,
    config,
    setConfig,
    setModePreset,
    toggleModel,
    toggleExplanation,
  } = useStudio();

  const capabilitiesQuery = useQuery({
    queryKey: ['capabilities'],
    queryFn: ({ signal }) => fetchCapabilities(signal),
    staleTime: 60_000,
  });

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: ({ signal }) => fetchModels(signal),
    staleTime: 60_000,
  });

  const capabilitiesReady = Boolean(capabilitiesQuery.data && modelsQuery.data);
  const serverMaxCombos =
    typeof capabilitiesQuery.data?.limits?.max_explanation_combinations === 'number'
      ? capabilitiesQuery.data.limits.max_explanation_combinations
      : ENGINE_LIMITS.maxExplanationCombinations;
  const serverModes = capabilitiesQuery.data?.modes ?? [];
  const serverModels = capabilitiesQuery.data?.models ?? [];
  const serverXai = capabilitiesQuery.data?.xai_methods ?? [];
  const modelMetaById = new Map((modelsQuery.data ?? []).map((m) => [m.model_id, m]));

  const validation = validateAnalysisRequest(config);
  const prereqs = validateStudioPrerequisites({
    upload,
    linkageMode,
    selectedPatientId,
    newPatientAlias,
    patients: selectedPatientId ? [{ id: selectedPatientId }] : [],
    config,
  });
  const selectedModels = validation.selectedModels;
  const comboCount = validation.combinationCount;
  const comboWithinLimit = comboCount <= serverMaxCombos;

  const proxyAllowed =
    config.mode !== 'quick' && config.run_segmentation && config.explanations.length > 0;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'RadiLens', to: '/dashboard' },
        { label: 'AI Diagnostic Studio', to: '/studio/upload' },
        { label: 'Configuration' },
      ]}
    >
      <div className="flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Analysis Configuration</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Step 2 of 4: Select analysis mode, classifiers, explainability methods, and segmentation options.
          </p>
        </div>
        <StudioStepper currentStep={2} />
        {(capabilitiesQuery.isError || modelsQuery.isError) && (
          <div className="p-sm rounded-sm bg-error-container text-on-error-container text-body-sm flex items-center justify-between gap-sm">
            <span>Unable to load live server capabilities and model availability. Configuration is locked until backend metadata loads.</span>
            <button
              type="button"
              onClick={() => {
                void capabilitiesQuery.refetch();
                void modelsQuery.refetch();
              }}
              className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
            >
              Retry
            </button>
          </div>
        )}
      </div>

      {/* Mode Selection */}
      <section className="flex flex-col gap-sm">
        <h2 className="font-title text-title-lg text-on-surface">1. Analysis Mode</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-md" role="radiogroup" aria-label="Analysis mode">
          {MODE_CARDS.map((card) => {
            const active = config.mode === card.id;
            const supported = serverModes.includes(card.id);
            return (
              <button
                key={card.id}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={!supported}
                onClick={() => setModePreset(card.id)}
                className={`text-left rounded-md p-md flex flex-col gap-xs transition-colors ${
                  active
                    ? 'bg-primary-container/30 border-2 border-primary'
                    : 'bg-surface-card border border-outline hover:border-primary'
                }`}
              >
                <div className="flex items-center justify-between gap-xs">
                  <span className={`font-title text-title-md ${active ? 'text-on-primary-container' : 'text-on-surface'}`}>
                    {card.title}
                  </span>
                  <span
                    className={`font-label text-label-md px-xs py-micro rounded-full ${
                      active ? 'text-primary bg-primary-container' : 'text-text-muted'
                    }`}
                  >
                    {active ? 'Selected' : card.badge}
                  </span>
                </div>
                <p className="font-body text-body-sm text-on-surface-variant">{card.desc}</p>
              </button>
            );
          })}
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-lg">
        {/* Left 7 cols */}
        <div className="lg:col-span-7 flex flex-col gap-lg">
          <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between">
              <h2 className="font-title text-title-lg text-on-surface">2. Classifiers (Exact Backend IDs)</h2>
              <span className="font-label text-label-md text-on-surface-variant tabular-nums">
                {selectedModels.length} selected
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
              {CLASSIFIERS.map((model) => {
                const checked = selectedModels.includes(model.id);
                const liveMeta = modelMetaById.get(model.id);
                const available =
                  serverModels.includes(model.id) &&
                  (liveMeta ? liveMeta.checkpoint_available : true);
                return (
                  <label
                    key={model.id}
                    className={`p-sm rounded-sm border flex items-start gap-xs ${
                      !available
                        ? 'border-outline bg-surface-muted/60 opacity-60 cursor-not-allowed'
                        : checked
                          ? 'border-primary bg-primary-container/20 cursor-pointer'
                          : 'border-outline bg-surface hover:border-primary cursor-pointer'
                    }`}
                  >
                    <input
                      type={config.mode === 'comparative' ? 'checkbox' : 'radio'}
                      name="classifier-selection"
                      checked={checked}
                      disabled={!available}
                      onChange={() => toggleModel(model.id)}
                      className="mt-micro rounded-xs text-primary focus:ring-primary"
                    />
                    <div>
                      <div className="flex items-center gap-xs">
                        <span className="font-title text-title-md text-on-surface">
                          {liveMeta?.display_name ?? model.name}
                        </span>
                        <span className="font-mono text-mono-sm text-primary">{model.id}</span>
                      </div>
                      <p className="font-body text-body-sm text-on-surface-variant">
                        {liveMeta
                          ? liveMeta.checkpoint_available
                            ? `${liveMeta.architecture_label ?? model.architecture} · v${liveMeta.model_version}`
                            : 'Checkpoint unavailable on server'
                          : model.architecture}
                      </p>
                    </div>
                  </label>
                );
              })}
            </div>
          </section>

          <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <div className="flex items-center justify-between">
              <h2 className="font-title text-title-lg text-on-surface">3. Explainability Methods</h2>
              <span className="font-label text-label-md text-on-surface-variant tabular-nums">
                {config.explanations.length} selected
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-sm">
              {XAI_METHODS.map((tech) => {
                const checked = config.explanations.includes(tech.id);
                const serverSupported = serverXai.includes(tech.id);
                const disabledInQuick = (config.mode === 'quick' && !tech.supportedInQuick) || !serverSupported;
                return (
                  <label
                    key={tech.id}
                    className={`p-sm rounded-sm border flex items-start gap-xs ${
                      disabledInQuick
                        ? 'border-outline bg-surface-muted/60 opacity-60 cursor-not-allowed'
                        : checked
                          ? 'border-primary bg-primary-container/20 cursor-pointer'
                          : 'border-outline bg-surface hover:border-primary cursor-pointer'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={disabledInQuick}
                      onChange={() => toggleExplanation(tech.id)}
                      className="mt-micro rounded-xs text-primary focus:ring-primary"
                    />
                    <div>
                      <span className="font-title text-title-md text-on-surface block">
                        {tech.name}{' '}
                        <span className="font-mono text-mono-sm text-primary">{tech.id}</span>
                      </span>
                      <span className="font-body text-body-sm text-on-surface-variant">
                        {disabledInQuick ? 'Unavailable in Quick mode.' : tech.summary}
                      </span>
                    </div>
                  </label>
                );
              })}
            </div>
          </section>
        </div>

        {/* Right 5 cols */}
        <div className="lg:col-span-5 flex flex-col gap-md">
          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm">
            <div className="flex items-center justify-between">
              <h2 className="font-title text-title-md text-on-surface">Workload Combination Limit</h2>
              <span
                className={`font-mono text-mono-sm px-xs py-micro rounded-full tabular-nums ${
                  comboWithinLimit
                    ? 'bg-success-container text-on-success-container'
                    : 'bg-error-container text-on-error-container'
                }`}
              >
                {comboCount} / {serverMaxCombos} max
              </span>
            </div>
            <p className="font-body text-body-sm text-on-surface-variant tabular-nums">
              {selectedModels.length} model{selectedModels.length === 1 ? '' : 's'} ×{' '}
              {config.explanations.length} explanation{config.explanations.length === 1 ? '' : 's'} ={' '}
              {comboCount} combinations (server limit: {serverMaxCombos}).
            </p>
            {!validation.valid && (
              <div className="p-sm rounded-sm bg-error-container text-on-error-container space-y-micro" role="alert">
                {validation.errors.map((err) => (
                  <p key={err} className="font-body text-body-sm flex items-start gap-xs">
                    <AlertCircle className="w-4 h-4 mt-micro shrink-0" aria-hidden="true" />
                    <span>{err}</span>
                  </p>
                ))}
              </div>
            )}
          </article>

          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
            <h2 className="font-title text-title-md text-on-surface">4. Segmentation &amp; Output Options</h2>

            <label className="flex items-start justify-between gap-sm cursor-pointer">
              <div>
                <span className="font-label text-label-lg text-on-surface block">Enable lung segmentation</span>
                <span className="font-body text-body-sm text-text-muted">
                  Generate anatomical left/right/combined lung masks.
                </span>
              </div>
              <input
                type="checkbox"
                checked={config.run_segmentation}
                onChange={(e) => {
                  const enabled = e.target.checked;
                  setConfig((prev) => ({
                    ...prev,
                    run_segmentation: enabled,
                    use_lung_focused_input: enabled ? prev.use_lung_focused_input : false,
                    compute_attribution_proxy: enabled ? prev.compute_attribution_proxy : false,
                  }));
                }}
                className="mt-micro rounded-xs text-primary focus:ring-primary"
              />
            </label>

            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Classification input</span>
              <select
                value={config.use_lung_focused_input ? 'lung_focused' : 'original'}
                onChange={(e) =>
                  setConfig((prev) => ({
                    ...prev,
                    use_lung_focused_input: e.target.value === 'lung_focused',
                    run_segmentation: e.target.value === 'lung_focused' ? true : prev.run_segmentation,
                  }))
                }
                className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm focus:border-primary"
              >
                <option value="original">Original frontal radiograph</option>
                <option value="lung_focused">Lung-focused input (enables segmentation)</option>
              </select>
            </label>

            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Explanation target class</span>
              <select
                value={config.target_class_index === null ? 'predicted' : String(config.target_class_index)}
                onChange={(e) => {
                  const v = e.target.value;
                  setConfig((prev) => ({
                    ...prev,
                    target_class_index: v === 'predicted' ? null : (Number(v) as 0 | 1),
                  }));
                }}
                className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm focus:border-primary"
              >
                <option value="predicted">Predicted class (auto)</option>
                <option value="0">NORMAL (index 0)</option>
                <option value="1">PNEUMONIA (index 1)</option>
              </select>
            </label>

            <label className="flex items-start gap-xs cursor-pointer">
              <input
                type="checkbox"
                checked={config.save_artifacts}
                onChange={(e) => setConfig((prev) => ({ ...prev, save_artifacts: e.target.checked }))}
                className="mt-micro rounded-xs text-primary focus:ring-primary"
              />
              <span className="font-body text-body-sm text-on-surface">
                Save generated artifacts to private storage
              </span>
            </label>

            <label
              className={`flex items-start gap-xs ${
                proxyAllowed ? 'cursor-pointer' : 'opacity-60 cursor-not-allowed'
              }`}
            >
              <input
                type="checkbox"
                checked={config.compute_attribution_proxy && proxyAllowed}
                disabled={!proxyAllowed}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, compute_attribution_proxy: e.target.checked }))
                }
                className="mt-micro rounded-xs text-primary focus:ring-primary"
              />
              <span className="font-body text-body-sm text-on-surface">
                Compute experimental attribution coverage proxy{' '}
                <span className="text-text-muted">(requires non-Quick mode, segmentation, and XAI)</span>
              </span>
            </label>

            <details className="pt-sm border-t border-outline group">
              <summary className="font-label text-label-md text-primary cursor-pointer list-none flex items-center justify-between">
                <span>Advanced Options (Bounded)</span>
                <ChevronDown className="w-[18px] h-[18px] group-open:rotate-180 transition-transform" aria-hidden="true" />
              </summary>
              <div className="mt-sm flex flex-col gap-xs">
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">
                    Attribution proxy threshold (0.10 – 0.90)
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    min={0.1}
                    max={0.9}
                    value={config.attribution_proxy_threshold}
                    onChange={(e) => {
                      const val = Math.min(0.9, Math.max(0.1, Number(e.target.value) || 0.5));
                      setConfig((prev) => ({ ...prev, attribution_proxy_threshold: val }));
                    }}
                    className="w-full min-h-10 px-sm py-xs rounded-sm bg-surface-card border border-outline text-body-sm tabular-nums"
                  />
                </label>
              </div>
            </details>

            <div className="flex items-center justify-between gap-sm pt-sm border-t border-outline">
              <Link
                to="/studio/upload"
                className="inline-flex items-center justify-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
              >
                Back
              </Link>
              <button
                type="button"
                disabled={!prereqs.valid || !capabilitiesReady || !comboWithinLimit}
                onClick={() => {
                  if (prereqs.valid) navigate('/studio/review');
                }}
                className={`inline-flex items-center justify-center gap-xs min-h-10 px-lg py-xs rounded-sm font-label text-label-lg transition-colors ${
                  prereqs.valid
                    ? 'bg-primary text-on-primary hover:bg-primary-hover'
                    : 'bg-surface-muted text-text-muted cursor-not-allowed'
                }`}
              >
                <span>Review &amp; Analyze</span>
                <ArrowRight className="w-[18px] h-[18px]" aria-hidden="true" />
              </button>
            </div>
            {!prereqs.valid && (
              <div className="p-sm rounded-sm bg-error-container text-on-error-container font-body text-body-sm">
                <p className="font-semibold mb-micro">Complete Step 1 prerequisites before continuing:</p>
                <ul className="list-disc pl-md space-y-micro">
                  {prereqs.issues.map((issue) => (
                    <li key={issue}>{issue}</li>
                  ))}
                </ul>
              </div>
            )}
          </article>
        </div>
      </div>
    </AppShell>
  );
}
