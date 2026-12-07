import { ArrowLeft, FileQuestion } from 'lucide-react';
import { Link } from 'react-router-dom';
import { AppShell } from './AppShell';
import { StatusBadge } from './StatusBadge';

export function RecordNotFoundState({
  recordType,
  recordId,
  backTo,
  backLabel,
}: {
  recordType: 'Analysis' | 'Report';
  recordId: string;
  backTo: string;
  backLabel: string;
}) {
  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: recordType === 'Report' ? 'Reports' : 'Analysis History', to: backTo },
        { label: `${recordType} Not Found` },
      ]}
    >
      <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm max-w-2xl mx-auto w-full text-center flex flex-col items-center gap-md">
        <div className="w-14 h-14 rounded-full bg-warning-container text-on-warning-container flex items-center justify-center">
          <FileQuestion className="w-7 h-7" aria-hidden="true" />
        </div>
        <StatusBadge tone="warning" label="Record Not Found" />
        <h1 className="font-headline text-headline-md text-on-surface">
          {recordType} <span className="font-mono">{recordId}</span> does not exist
        </h1>
        <p className="font-body text-body-md text-on-surface-variant">
          The requested {recordType.toLowerCase()} identifier was deleted or is not present in the current in-memory demonstration session.
        </p>
        <div className="flex flex-wrap justify-center gap-sm pt-xs">
          <Link
            to={backTo}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            {backLabel}
          </Link>
          <Link
            to="/studio/upload"
            className="inline-flex items-center min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            Start New Analysis
          </Link>
        </div>
      </section>
    </AppShell>
  );
}
