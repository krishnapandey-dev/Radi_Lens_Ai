import { AlertTriangle, BookOpen, Cpu, FileWarning, ShieldCheck } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { ENGINE_LIMITS } from '../../mocks/mockData';

type HelpTab = 'workflow' | 'predictions' | 'limits' | 'legal';

export function HelpMethodologyPage() {
  const [activeTab, setActiveTab] = useState<HelpTab>('workflow');

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Help & Methodology' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            Help, Methodology & Legal Notice
          </h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Workflow guidance, scientific limitations, engine resource boundaries, and governance status.
          </p>
        </div>

        <Link
          to="/system-states"
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg self-start sm:self-center"
        >
          <FileWarning className="w-4 h-4" aria-hidden="true" />
          View System & Error States
        </Link>
      </div>

      {/* Tabs */}
      <div role="tablist" aria-label="Documentation sections" className="flex flex-wrap gap-xs">
        {(
          [
            { id: 'workflow', label: 'How to Run an Analysis' },
            { id: 'predictions', label: 'Predictions & XAI' },
            { id: 'limits', label: 'Image Requirements & Limits' },
            { id: 'legal', label: 'About, Privacy & Terms' },
          ] as const
        ).map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={`min-h-10 px-md py-xs rounded-sm font-label text-label-lg ${
                active
                  ? 'bg-primary-container text-on-primary-container'
                  : 'bg-surface-card border border-outline text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === 'workflow' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center gap-xs">
            <BookOpen className="w-5 h-5 text-primary" aria-hidden="true" />
            <h2 className="font-title text-title-lg text-on-surface">
              Four-Step AI Diagnostic Studio Workflow
            </h2>
          </div>
          <ol className="grid grid-cols-1 md:grid-cols-2 gap-md">
            <li className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-mono text-mono-sm text-primary font-semibold">01 · Upload & Linkage</span>
              <h3 className="font-title text-title-md text-on-surface mt-micro">
                Select Radiograph & Screening Confirmation
              </h3>
              <p className="font-body text-body-sm text-on-surface-variant mt-micro">
                Load a frontal PA/AP chest radiograph (JPEG or PNG), optionally link a pseudonymous patient cohort, and confirm frontal-view screening before proceeding.
              </p>
            </li>
            <li className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-mono text-mono-sm text-primary font-semibold">02 · Configure</span>
              <h3 className="font-title text-title-md text-on-surface mt-micro">
                Choose Mode, Classifiers & XAI
              </h3>
              <p className="font-body text-body-sm text-on-surface-variant mt-micro">
                Pick Quick, Detailed, or Comparative mode, select up to {ENGINE_LIMITS.maxSelectedModels} models, and choose attribution methods (Grad-CAM, Grad-CAM++, LIME, or SHAP).
              </p>
            </li>
            <li className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-mono text-mono-sm text-primary font-semibold">03 · Review & Run</span>
              <h3 className="font-title text-title-md text-on-surface mt-micro">
                Inspect Guardrails & Execute Demo
              </h3>
              <p className="font-body text-body-sm text-on-surface-variant mt-micro">
                Verify suitability gating status and launch the simulated inference sequence to inspect stage-by-stage completion.
              </p>
            </li>
            <li className="p-md rounded-sm bg-surface border border-outline">
              <span className="font-mono text-mono-sm text-primary font-semibold">04 · Results & Reports</span>
              <h3 className="font-title text-title-md text-on-surface mt-micro">
                Inspect Viewer & Generate A4 Preview
              </h3>
              <p className="font-body text-body-sm text-on-surface-variant mt-micro">
                Compare uncalibrated probabilities, toggle XAI overlays and lung masks, and print an A4 research report from the Report Center.
              </p>
            </li>
          </ol>
        </section>
      )}

      {activeTab === 'predictions' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center gap-xs">
            <Cpu className="w-5 h-5 text-primary" aria-hidden="true" />
            <h2 className="font-title text-title-lg text-on-surface">
              Interpreting Predictions, Attribution Maps & Coverage Proxies
            </h2>
          </div>
          <div className="flex flex-col gap-sm font-body text-body-sm text-on-surface-variant">
            <div className="p-md rounded-sm bg-surface border border-outline">
              <h3 className="font-title text-title-md text-on-surface">Uncalibrated Model Scores</h3>
              <p className="mt-micro">
                Softmax probabilities represent relative network activations under the configured threshold (default 0.50) and must not be equated with clinical certainty or diagnostic sensitivity/specificity.
              </p>
            </div>
            <div className="p-md rounded-sm bg-surface border border-outline">
              <h3 className="font-title text-title-md text-on-surface">Attribution Maps (XAI)</h3>
              <p className="mt-micro">
                Grad-CAM and Grad-CAM++ emit non-negative activation maps, whereas LIME and SHAP emit signed positive/negative feature attributions. Heatmaps explain model sensitivity and are not confirmed lesion boundaries.
              </p>
            </div>
            <div className="p-md rounded-sm bg-warning-container/60 border border-warning/30 text-on-warning-container">
              <h3 className="font-title text-title-md">Experimental Attribution Coverage Proxy</h3>
              <p className="mt-micro">
                Overlap between high-activation attribution pixels and the segmented lung field is an experimental research proxy only—it is not a validated RALE or clinical severity score.
              </p>
            </div>
          </div>
        </section>
      )}

      {activeTab === 'limits' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="flex items-center gap-xs">
            <ShieldCheck className="w-5 h-5 text-primary" aria-hidden="true" />
            <h2 className="font-title text-title-lg text-on-surface">
              Image Requirements & Backend Resource Guardrails
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border border-outline border-collapse font-body text-body-sm">
              <thead className="bg-surface-muted border-b border-outline">
                <tr>
                  <th className="px-md py-xs font-label text-label-md">Constraint</th>
                  <th className="px-md py-xs font-label text-label-md">Enforced Limit</th>
                  <th className="px-md py-xs font-label text-label-md">Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline tabular-nums">
                <tr>
                  <td className="px-md py-xs font-medium text-on-surface">Supported Formats</td>
                  <td className="px-md py-xs font-mono text-mono-sm">JPEG, PNG</td>
                  <td className="px-md py-xs text-on-surface-variant">Consistent decoding & EXIF orientation handling</td>
                </tr>
                <tr>
                  <td className="px-md py-xs font-medium text-on-surface">Maximum Payload Size</td>
                  <td className="px-md py-xs font-mono text-mono-sm">
                    {Math.round(ENGINE_LIMITS.maxImageBytes / (1024 * 1024))} MiB
                  </td>
                  <td className="px-md py-xs text-on-surface-variant">Prevents memory exhaustion on CPU-first hosts</td>
                </tr>
                <tr>
                  <td className="px-md py-xs font-medium text-on-surface">Maximum Dimensions</td>
                  <td className="px-md py-xs font-mono text-mono-sm">
                    {ENGINE_LIMITS.maxImageWidth} × {ENGINE_LIMITS.maxImageHeight} px (
                    {(ENGINE_LIMITS.maxImagePixels / 1_000_000).toFixed(0)} MP)
                  </td>
                  <td className="px-md py-xs text-on-surface-variant">Protects against decompression bombs</td>
                </tr>
                <tr>
                  <td className="px-md py-xs font-medium text-on-surface">LIME Perturbation Samples</td>
                  <td className="px-md py-xs font-mono text-mono-sm">
                    {ENGINE_LIMITS.minLimeSamples}–{ENGINE_LIMITS.maxLimeSamples} (default{' '}
                    {ENGINE_LIMITS.defaultLimeSamples})
                  </td>
                  <td className="px-md py-xs text-on-surface-variant">Bounded CPU execution latency</td>
                </tr>
                <tr>
                  <td className="px-md py-xs font-medium text-on-surface">SHAP Evaluations</td>
                  <td className="px-md py-xs font-mono text-mono-sm">
                    {ENGINE_LIMITS.minShapEvals}–{ENGINE_LIMITS.maxShapEvals} (default{' '}
                    {ENGINE_LIMITS.defaultShapEvals})
                  </td>
                  <td className="px-md py-xs text-on-surface-variant">Bounded Partition explainer runtime</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      {activeTab === 'legal' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <div className="p-md rounded-sm bg-warning-container text-on-warning-container border border-warning/30 flex items-start gap-sm">
            <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" aria-hidden="true" />
            <div>
              <div className="flex flex-wrap items-center gap-xs">
                <h2 className="font-title text-title-md">Pending Legal Review</h2>
                <StatusBadge tone="warning" label="Draft Governance Notice" />
              </div>
              <p className="font-body text-body-sm mt-micro">
                Privacy Policy, Terms of Research Use, and regulatory disclaimers are provisional placeholders awaiting institutional legal sign-off. Do not claim HIPAA/GDPR/CE/FDA certification.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-md font-body text-body-sm text-on-surface-variant">
            <article className="p-md rounded-sm bg-surface border border-outline flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-title text-title-md text-on-surface">Research Data Handling</h3>
                <StatusBadge tone="warning" label="Pending Legal Review" />
              </div>
              <p>
                RadiLens V2 Phase 2.2 operates purely in client memory for UI demonstration. Uploaded radiographs are not transmitted to external servers or stored in browser localStorage.
              </p>
            </article>
            <article className="p-md rounded-sm bg-surface border border-outline flex flex-col gap-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-title text-title-md text-on-surface">Non-Clinical Scope</h3>
                <StatusBadge tone="warning" label="Research Use Only" />
              </div>
              <p>
                RadiLens V2 is a research-stage decision-support prototype and is not cleared for primary clinical diagnosis, triage, or patient management.
              </p>
            </article>
          </div>
        </section>
      )}
    </AppShell>
  );
}
