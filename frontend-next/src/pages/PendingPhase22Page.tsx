import { ArrowLeft, Clock } from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from '../components/ui/AppShell';
import { StatusBadge } from '../components/ui/StatusBadge';

export function PendingPhase22Page({
  title,
  stitchRef,
  description,
}: {
  title: string;
  stitchRef: string;
  description: string;
}) {
  return (
    <AppShell breadcrumbs={[{ label: 'RadiLens', to: '/dashboard' }, { label: title }]}>
      <div className="bg-surface-card border border-outline rounded-md p-xl max-w-2xl mx-auto my-lg flex flex-col gap-md shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-sm">
          <StatusBadge tone="warning" label="Pending — Phase 2.2" icon={Clock} />
          <span className="font-mono text-mono-sm text-text-muted">{stitchRef}</span>
        </div>
        <div>
          <h1 className="font-headline text-headline-md text-on-surface mb-xs">{title}</h1>
          <p className="font-body text-body-md text-on-surface-variant">{description}</p>
        </div>
        <div className="p-md rounded-sm bg-surface border border-outline font-body text-body-sm text-text-muted">
          This route is intentionally reserved for Phase 2.2. Phase 2.1 delivers the 7 Foundation screens and 7 Core AI Experience screens.
        </div>
        <div className="flex flex-wrap items-center gap-sm pt-xs">
          <Link
            to="/dashboard"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            <span>Back to Overview</span>
          </Link>
          <Link
            to="/studio/upload"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-lg hover:bg-surface-muted"
          >
            Open AI Diagnostic Studio
          </Link>
        </div>
      </div>
    </AppShell>
  );
}
