import { useQuery } from '@tanstack/react-query';
import { ArrowRight, Cpu, Layers, Loader2, X } from 'lucide-react';
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import { fetchCapabilities, fetchModels } from '../../services/apiClient';
import type { ModelId, ModelMetadataItem } from '../../types/radiology';

export function ModelLibraryPage() {
  const navigate = useNavigate();
  const { setConfig } = useStudio();
  const [selectedModel, setSelectedModel] = useState<ModelMetadataItem | null>(null);

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: ({ signal }) => fetchModels(signal),
    staleTime: 60_000,
  });

  const capabilitiesQuery = useQuery({
    queryKey: ['capabilities'],
    queryFn: ({ signal }) => fetchCapabilities(signal),
    staleTime: 60_000,
  });

  const handleUseInStudio = (model: ModelMetadataItem) => {
    const mid = model.model_id as ModelId;
    setConfig((prev) => ({
      ...prev,
      primary_model_id: mid,
      model_ids: prev.mode === 'comparative' ? prev.model_ids : [mid],
    }));
    navigate('/studio/configure');
  };

  const models = modelsQuery.data ?? [];
  const xaiMethods = capabilitiesQuery.data?.xai_methods ?? [];

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Model Library' }]}>
      <div>
        <h1 className="font-headline text-headline-lg text-on-surface">Model Library</h1>
        <p className="font-body text-body-md text-on-surface-variant">
          Registered chest radiograph classifiers, checkpoint availability, preprocessing specs, and supported explainability methods.
        </p>
      </div>

      {modelsQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading model registry from backend...</span>
        </div>
      ) : modelsQuery.isError ? (
        <div className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container flex items-center justify-between">
          <span>Failed to load model metadata from backend.</span>
          <button
            type="button"
            onClick={() => void modelsQuery.refetch()}
            className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
          >
            Retry
          </button>
        </div>
      ) : (
        <section className="grid grid-cols-1 md:grid-cols-2 gap-md">
          {models.map((model) => (
            <article
              key={model.model_id}
              className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col justify-between gap-md"
            >
              <div className="space-y-sm">
                <div className="flex items-start justify-between gap-sm">
                  <div>
                    <div className="flex items-center gap-xs">
                      <Cpu className="w-5 h-5 text-primary" aria-hidden="true" />
                      <h2 className="font-title text-title-lg text-on-surface">{model.display_name}</h2>
                    </div>
                    <p className="font-mono text-mono-sm text-text-muted mt-micro">
                      {model.model_id} · {model.architecture_label ?? model.timm_model_name ?? 'Classifier'}
                    </p>
                  </div>
                  <StatusBadge
                    tone={model.checkpoint_available ? 'success' : 'error'}
                    label={model.checkpoint_available ? 'Checkpoint Ready' : 'Missing'}
                  />
                </div>

                <dl className="grid grid-cols-2 gap-xs text-body-sm pt-xs border-t border-outline">
                  <div>
                    <dt className="text-text-muted">Version</dt>
                    <dd className="font-mono text-on-surface">{model.model_version}</dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Input Size</dt>
                    <dd className="tabular-nums text-on-surface">
                      {model.preprocessing.input_size.join('×')} ({model.preprocessing.color_mode})
                    </dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Default Threshold</dt>
                    <dd className="tabular-nums text-on-surface">{model.default_threshold.toFixed(2)}</dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Parameters</dt>
                    <dd className="tabular-nums text-on-surface">
                      {model.parameter_count ? `${(model.parameter_count / 1e6).toFixed(1)}M` : '—'}
                    </dd>
                  </div>
                </dl>

                {xaiMethods.length > 0 && (
                  <div className="flex flex-wrap gap-micro pt-xs">
                    {xaiMethods.map((tech) => (
                      <span
                        key={tech}
                        className="px-xs py-micro rounded-xs bg-surface-muted font-mono text-xs text-on-surface-variant"
                      >
                        {tech}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between gap-sm pt-sm border-t border-outline">
                <button
                  type="button"
                  onClick={() => setSelectedModel(model)}
                  className="inline-flex items-center gap-micro font-label text-label-md text-primary hover:underline"
                >
                  <Layers className="w-4 h-4" aria-hidden="true" />
                  <span>Inspect Specs</span>
                </button>
                <button
                  type="button"
                  disabled={!model.checkpoint_available}
                  onClick={() => handleUseInStudio(model)}
                  className="inline-flex items-center gap-xs min-h-9 px-md rounded-sm bg-primary text-on-primary hover:bg-primary-hover disabled:opacity-50 font-label text-label-md"
                >
                  <span>Use in Studio</span>
                  <ArrowRight className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>
            </article>
          ))}
        </section>
      )}

      {selectedModel && (
        <div
          className="fixed inset-0 z-50 bg-on-surface/40 flex items-center justify-center p-md"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-surface-card border border-outline rounded-md p-lg max-w-lg w-full shadow-lg space-y-md">
            <div className="flex items-center justify-between">
              <h2 className="font-title text-title-lg text-on-surface">{selectedModel.display_name}</h2>
              <button
                type="button"
                onClick={() => setSelectedModel(null)}
                aria-label="Close specifications"
                className="p-micro rounded-xs hover:bg-surface-muted"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
            <dl className="space-y-xs text-body-sm">
              <div>
                <dt className="text-text-muted">Metadata Source</dt>
                <dd className="font-mono text-on-surface">{selectedModel.metadata_source}</dd>
              </div>
              <div>
                <dt className="text-text-muted">Resize Strategy</dt>
                <dd className="font-mono text-on-surface">{selectedModel.preprocessing.resize_strategy}</dd>
              </div>
              <div>
                <dt className="text-text-muted">Checkpoint SHA-256</dt>
                <dd className="font-mono text-xs break-all text-on-surface">{selectedModel.expected_sha256}</dd>
              </div>
              <div>
                <dt className="text-text-muted">Research Limitations</dt>
                <dd className="text-on-surface-variant">
                  {selectedModel.preprocessing.notes || 'Research-stage binary classifier; raw softmax outputs are not calibrated clinical probabilities.'}
                </dd>
              </div>
            </dl>
          </div>
        </div>
      )}
    </AppShell>
  );
}
