import { FlaskConical } from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from '../components/ui/AppShell';

const IMPLEMENTED_ROUTES = [
  { group: 'Foundation (7)', label: 'Public Landing Page', to: '/', ref: 'radilens_public_landing_page' },
  { group: 'Foundation (7)', label: 'Sign In', to: '/auth/sign-in', ref: 'radilens_sign_in' },
  { group: 'Foundation (7)', label: 'Create Account', to: '/auth/create-account', ref: 'radilens_create_account' },
  { group: 'Foundation (7)', label: 'Password Recovery', to: '/auth/password-recovery', ref: 'radilens_password_recovery' },
  { group: 'Foundation (7)', label: 'Verify Email', to: '/auth/verify-email', ref: 'radilens_verify_email' },
  { group: 'Foundation (7)', label: 'Research Onboarding', to: '/onboarding', ref: 'radilens_research_onboarding' },
  { group: 'Foundation (7)', label: 'Overview Dashboard', to: '/dashboard', ref: 'radilens_overview_dashboard' },
  { group: 'Core AI (7)', label: 'Studio: Image Upload', to: '/studio/upload', ref: 'radilens_studio_image_upload' },
  { group: 'Core AI (7)', label: 'Studio: Configuration', to: '/studio/configure', ref: 'radilens_studio_configuration' },
  { group: 'Core AI (7)', label: 'Studio: Review & Processing', to: '/studio/review', ref: 'radilens_studio_review_processing' },
  { group: 'Core AI (7)', label: 'Results: Explainability', to: '/results/ANL-2026-0842', ref: 'radilens_results_explainability' },
  { group: 'Core AI (7)', label: 'Results: Lung Segmentation', to: '/results/ANL-2026-0842/segmentation', ref: 'radilens_lung_segmentation' },
  { group: 'Core AI (7)', label: 'Results: Experimental Severity', to: '/results/ANL-2026-0842/severity', ref: 'radilens_experimental_severity' },
  { group: 'Core AI (7)', label: 'Results: Model Comparison', to: '/results/ANL-2026-0842/comparison', ref: 'radilens_model_comparison' },
];

export function DevPreviewPage() {
  return (
    <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: 'Dev Layout Preview' }]}>
      <div className="p-md rounded-md bg-primary-container/50 border border-primary/30 flex items-start gap-sm">
        <FlaskConical className="w-5 h-5 text-primary mt-micro shrink-0" aria-hidden="true" />
        <div>
          <h1 className="font-headline text-headline-md text-on-surface">
            Development-Only Layout Preview
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Excluded from production Vite builds (<code className="font-mono text-mono-sm">import.meta.env.DEV</code>). Use these links to inspect all 14 implemented Phase 2.1 screens directly.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
        {IMPLEMENTED_ROUTES.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            className="bg-surface-card border border-outline rounded-md p-md hover:border-primary flex items-center justify-between gap-sm"
          >
            <div>
              <span className="font-label text-label-md text-primary block">{item.group}</span>
              <span className="font-title text-title-md text-on-surface">{item.label}</span>
              <span className="font-mono text-mono-sm text-text-muted block">{item.ref}</span>
            </div>
            <span className="font-mono text-mono-sm text-on-surface-variant">{item.to}</span>
          </Link>
        ))}
      </div>
    </AppShell>
  );
}
