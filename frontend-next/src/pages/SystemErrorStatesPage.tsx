import {
  AlertTriangle,
  ArrowLeft,
  Ban,
  CloudOff,
  FileQuestion,
  Lock,
  ServerCrash,
} from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../components/ui/AppShell';
import { StatusBadge } from '../components/ui/StatusBadge';

export type SystemStateId = 'network' | '401' | '403' | 'notfound' | '503' | 'unsaved';

const STATE_CONFIG: Record<
  SystemStateId,
  {
    code: string;
    title: string;
    summary: string;
    primaryLabel: string;
    primaryTo: string;
    secondaryLabel: string;
    secondaryTo: string;
    icon: typeof CloudOff;
  }
> = {
  network: {
    code: 'Network Error',
    title: 'Unable to Reach Inference Service',
    summary:
      'The browser could not establish a connection to the RadiLens inference host. In Phase 2.2 demo mode, simulated workflows remain available offline.',
    primaryLabel: 'Return to Studio Upload',
    primaryTo: '/studio/upload',
    secondaryLabel: 'Go to Overview',
    secondaryTo: '/dashboard',
    icon: CloudOff,
  },
  '401': {
    code: 'HTTP 401',
    title: 'Research Session Expired',
    summary:
      'Your local demonstration session token is no longer active. Sign in again to continue managing linked cohorts and analysis runs.',
    primaryLabel: 'Sign In Again',
    primaryTo: '/auth/sign-in',
    secondaryLabel: 'Back to Landing',
    secondaryTo: '/',
    icon: Lock,
  },
  '403': {
    code: 'HTTP 403',
    title: 'Access Restricted',
    summary:
      'This resource belongs to a different individual researcher scope or requires explicit trusted-reviewer acknowledgment.',
    primaryLabel: 'Return to Dashboard',
    primaryTo: '/dashboard',
    secondaryLabel: 'Help & Methodology',
    secondaryTo: '/help',
    icon: Ban,
  },
  notfound: {
    code: 'HTTP 404',
    title: 'Page or Resource Not Found',
    summary:
      'The requested route, analysis ID, or patient identifier does not exist in the RadiLens workspace.',
    primaryLabel: 'Return to Overview',
    primaryTo: '/dashboard',
    secondaryLabel: 'Open Analysis History',
    secondaryTo: '/history',
    icon: FileQuestion,
  },
  '503': {
    code: 'HTTP 503',
    title: 'Inference Worker Temporarily Unavailable',
    summary:
      'The CPU inference worker is currently saturated or restarting. Wait briefly before retrying or inspect existing cached runs.',
    primaryLabel: 'Inspect Analysis History',
    primaryTo: '/history',
    secondaryLabel: 'Open Studio',
    secondaryTo: '/studio/upload',
    icon: ServerCrash,
  },
  unsaved: {
    code: 'Unsaved Changes',
    title: 'Discard Unsaved Configuration?',
    summary:
      'You have modified studio parameters or patient metadata that have not been submitted yet.',
    primaryLabel: 'Resume Editing in Studio',
    primaryTo: '/studio/configure',
    secondaryLabel: 'Discard & Go to Dashboard',
    secondaryTo: '/dashboard',
    icon: AlertTriangle,
  },
};

export function SystemErrorStatesPage({
  initialState = 'network',
}: {
  initialState?: SystemStateId;
}) {
  const [selectedState, setSelectedState] = useState<SystemStateId>(initialState);
  const current = STATE_CONFIG[selectedState];
  const Icon = current.icon;

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: 'System & Error States' },
      ]}
    >
      <div className="flex flex-col gap-sm">
        <h1 className="font-headline text-headline-lg text-on-surface">
          System & Error State Reference
        </h1>
        <p className="font-body text-body-md text-on-surface-variant">
          Interactive preview of all 6 RadiLens error and recovery states (also rendered for unknown routes).
        </p>
      </div>

      {/* Interactive Switcher */}
      <div className="flex flex-wrap gap-xs" role="group" aria-label="Select system error state">
        {(Object.keys(STATE_CONFIG) as SystemStateId[]).map((id) => (
          <button
            key={id}
            type="button"
            onClick={() => setSelectedState(id)}
            className={`min-h-10 px-md py-xs rounded-sm font-label text-label-md ${
              selectedState === id
                ? 'bg-primary-container text-on-primary-container'
                : 'bg-surface-card border border-outline text-on-surface-variant hover:bg-surface-muted'
            }`}
          >
            {STATE_CONFIG[id].code}
          </button>
        ))}
      </div>

      {/* Rendered Recovery Card */}
      <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm max-w-2xl mx-auto w-full text-center flex flex-col items-center gap-md">
        <div className="w-14 h-14 rounded-full bg-error-container text-on-error-container flex items-center justify-center">
          <Icon className="w-7 h-7" aria-hidden="true" />
        </div>
        <StatusBadge tone={selectedState === 'unsaved' ? 'warning' : 'error'} label={current.code} />
        <h2 className="font-headline text-headline-md text-on-surface">{current.title}</h2>
        <p className="font-body text-body-md text-on-surface-variant max-w-lg">
          {current.summary}
        </p>
        <div className="flex flex-wrap justify-center gap-sm pt-xs">
          <Link
            to={current.primaryTo}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            {current.primaryLabel}
          </Link>
          <Link
            to={current.secondaryTo}
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            {current.secondaryLabel}
          </Link>
        </div>
      </section>
    </AppShell>
  );
}
