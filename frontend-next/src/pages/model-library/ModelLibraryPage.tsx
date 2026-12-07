import { ArrowRight, Cpu, Layers, X } from 'lucide-react';
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import { CLASSIFIERS, XAI_METHODS } from '../../mocks/mockData';
import type { ClassifierInfo } from '../../types/radiology';

const EXTRA_MODEL_SPECS: Record<
  ClassifierInfo['id'],
  { version: string; params: string; preprocessing: string; provenance: string; limitations: string }
> = {
  resnet18: {
    version: 'v2.1.0-cpu',
    params: '11.2M parameters',
    preprocessing: '224×224 Direct Bilinear, ImageNet RGB mean/std normalization',
    provenance: 'Research-stage chest radiograph binary checkpoint (SHA-256 verified on backend)',
    limitations: 'Lower spatial capacity than DenseNet121; raw softmax scores are uncalibrated.',
  },
  densenet121: {
    version: 'v2.1.0-cpu',
    params: '7.0M parameters',
    preprocessing: '224×224 Direct Bilinear, ImageNet RGB mean/std normalization',
    provenance: 'Research-stage chest radiograph binary checkpoint (SHA-256 verified on backend)',
    limitations: 'Dense skip connections can amplify border artifacts if non-frontal inputs are forced.',
  },
  vgg16: {
    version: 'v2.1.0-cpu',
    params: '134.3M parameters',
    preprocessing: '224×224 Direct Bilinear, ImageNet RGB mean/std normalization',
    provenance: 'Research-stage chest radiograph binary checkpoint (SHA-256 verified on backend)',
    limitations: 'High parameter footprint; slower CPU latency and higher sensitivity to contrast shifts.',
  },
  davit_tiny: {
    version: 'v2.1.0-cpu',
    params: '27.5M parameters',
    preprocessing: '224×224 Resize-256 Center-Crop-224 (verify exact training transform)',
    provenance: 'Dual Attention Vision Transformer binary checkpoint (SHA-256 verified on backend)',
    limitations: 'Attention-based attribution maps differ structurally from convolutional Grad-CAM.',
  },
};

export function ModelLibraryPage() {
  const navigate = useNavigate();
  const { setConfig } = useStudio();
  const [selectedModel, setSelectedModel] = useState<ClassifierInfo | null>(null);

  const handleUseInStudio = (model: ClassifierInfo) => {
    setConfig((prev) => ({
      ...prev,
      primary_model_id: model.id,
      model_ids: prev.mode === 'comparative' ? prev.model_ids : [model.id],
    }));
    navigate('/studio/configure');
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Model Library' }]}>
      <div>
        <h1 className="font-headline text-headline-lg text-on-surface">
          Model & Explainability Library
        </h1>
        <p className="font-body text-body-md text-on-surface-variant">
          Registered CPU-compatible pneumonia classifiers and supported attribution methods in RadiLens V2.
        </p>
      </div>

      {/* Classifier Grid */}
      <section className="flex flex-col gap-sm">
        <div className="flex items-center gap-xs">
          <Cpu className="w-5 h-5 text-primary" aria-hidden="true" />
          <h2 className="font-title text-title-lg text-on-surface">
            Pneumonia Classifiers (4 Registered Checkpoints)
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
          {CLASSIFIERS.map((model) => {
            const spec = EXTRA_MODEL_SPECS[model.id];
            return (
              <article
                key={model.id}
                className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col justify-between gap-md"
              >
                <div className="flex flex-col gap-xs">
                  <div className="flex items-center justify-between gap-sm">
                    <h3 className="font-title text-title-lg text-on-surface">{model.name}</h3>
                    <span className="font-mono text-mono-sm px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant">
                      {model.id}
                    </span>
                  </div>
                  <p className="font-label text-label-md text-primary">{model.architecture}</p>
                  <p className="font-body text-body-sm text-on-surface-variant">{model.summary}</p>
                </div>

                <div className="grid grid-cols-3 gap-xs p-sm rounded-sm bg-surface border border-outline font-body text-body-sm tabular-nums">
                  <div>
                    <span className="block text-text-muted text-label-md">Input</span>
                    <span className="font-mono text-mono-sm text-on-surface">{model.inputSize}</span>
                  </div>
                  <div>
                    <span className="block text-text-muted text-label-md">Threshold</span>
                    <span className="font-mono text-mono-sm text-on-surface">
                      {model.defaultThreshold.toFixed(2)}
                    </span>
                  </div>
                  <div>
                    <span className="block text-text-muted text-label-md">Footprint</span>
                    <span className="font-mono text-mono-sm text-on-surface">{spec.params.split(' ')[0]}</span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-sm pt-xs border-t border-outline">
                  <button
                    type="button"
                    onClick={() => setSelectedModel(model)}
                    className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
                  >
                    Inspect Details
                  </button>
                  <button
                    type="button"
                    onClick={() => handleUseInStudio(model)}
                    className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
                  >
                    Use in New Analysis
                    <ArrowRight className="w-4 h-4" aria-hidden="true" />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* Explainability Library */}
      <section className="flex flex-col gap-sm">
        <div className="flex items-center gap-xs">
          <Layers className="w-5 h-5 text-primary" aria-hidden="true" />
          <h2 className="font-title text-title-lg text-on-surface">
            Explainability Methods (4 Supported Techniques)
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
          {XAI_METHODS.map((xai) => (
            <article
              key={xai.id}
              className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col gap-xs"
            >
              <div className="flex items-center justify-between gap-sm">
                <h3 className="font-title text-title-md text-on-surface">{xai.name}</h3>
                <StatusBadge
                  tone={xai.attributionType === 'signed_contribution' ? 'primary' : 'neutral'}
                  label={
                    xai.attributionType === 'signed_contribution'
                      ? 'Signed Contribution'
                      : 'Non-Negative Activation'
                  }
                />
              </div>
              <p className="font-body text-body-sm text-on-surface-variant">{xai.summary}</p>
              <p className="font-mono text-mono-sm text-text-muted pt-xs">
                ID: {xai.id} · Quick mode: {xai.supportedInQuick ? 'Supported' : 'Detailed/Comparative only'}
              </p>
            </article>
          ))}
        </div>
      </section>

      {/* Slide-over Inspection Drawer */}
      {selectedModel && (
        <div className="fixed inset-0 z-50 bg-on-surface/40 flex justify-end">
          <aside
            role="dialog"
            aria-modal="true"
            aria-labelledby="model-drawer-title"
            className="w-full max-w-lg bg-surface-card h-full border-l border-outline shadow-xl p-lg flex flex-col justify-between overflow-y-auto"
          >
            <div className="flex flex-col gap-md">
              <div className="flex items-start justify-between gap-sm pb-md border-b border-outline">
                <div>
                  <span className="font-mono text-mono-sm text-primary">{selectedModel.id}</span>
                  <h2 id="model-drawer-title" className="font-headline text-headline-md text-on-surface">
                    {selectedModel.name}
                  </h2>
                  <p className="font-body text-body-sm text-on-surface-variant">
                    {selectedModel.architecture}
                  </p>
                </div>
                <button
                  type="button"
                  aria-label="Close model details"
                  onClick={() => setSelectedModel(null)}
                  className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline text-on-surface hover:bg-surface-muted"
                >
                  <X className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>

              <dl className="flex flex-col gap-sm text-body-sm">
                <div className="p-sm rounded-sm bg-surface border border-outline">
                  <dt className="font-label text-label-md text-text-muted">Version & Parameters</dt>
                  <dd className="font-mono text-mono-sm text-on-surface mt-micro">
                    {EXTRA_MODEL_SPECS[selectedModel.id].version} ·{' '}
                    {EXTRA_MODEL_SPECS[selectedModel.id].params}
                  </dd>
                </div>

                <div className="p-sm rounded-sm bg-surface border border-outline">
                  <dt className="font-label text-label-md text-text-muted">Preprocessing Pipeline</dt>
                  <dd className="text-on-surface mt-micro">
                    {EXTRA_MODEL_SPECS[selectedModel.id].preprocessing}
                  </dd>
                </div>

                <div className="p-sm rounded-sm bg-surface border border-outline">
                  <dt className="font-label text-label-md text-text-muted">Checkpoint Provenance</dt>
                  <dd className="text-on-surface mt-micro">
                    {EXTRA_MODEL_SPECS[selectedModel.id].provenance}
                  </dd>
                </div>

                <div className="p-sm rounded-sm bg-warning-container/60 border border-warning/30">
                  <dt className="font-label text-label-md text-on-warning-container">
                    Scientific Limitations
                  </dt>
                  <dd className="text-on-warning-container mt-micro">
                    {EXTRA_MODEL_SPECS[selectedModel.id].limitations}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="pt-md border-t border-outline flex justify-end gap-sm">
              <button
                type="button"
                onClick={() => setSelectedModel(null)}
                className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                Close
              </button>
              <button
                type="button"
                onClick={() => handleUseInStudio(selectedModel)}
                className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
              >
                Use in New Analysis
                <ArrowRight className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
          </aside>
        </div>
      )}
    </AppShell>
  );
}
