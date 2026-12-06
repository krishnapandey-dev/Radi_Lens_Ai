import { Archive, ArrowLeft, FileText, Pencil, ScanLine } from 'lucide-react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

export function PatientProfilePage() {
  const { patientId } = useParams();
  const navigate = useNavigate();
  const {
    patients,
    analyses,
    toggleArchivePatient,
    setLinkageMode,
    setSelectedPatientId,
  } = useStudio();

  const patient = patients.find((p) => p.id === patientId);

  if (!patient) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Patient Records', to: '/patients' },
          { label: patientId ?? 'Not Found' },
        ]}
      >
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm flex flex-col items-start gap-md">
          <StatusBadge tone="warning" label="Record Not Found" />
          <h1 className="font-headline text-headline-md text-on-surface">
            Patient record {patientId} was not found
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            The pseudonymous identifier may have been deleted or does not exist in this demonstration session.
          </p>
          <Link
            to="/patients"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            Return to Patient Registry
          </Link>
        </section>
      </AppShell>
    );
  }

  const linkedAnalyses = Object.values(analyses).filter((a) => a.patient_id === patient.id);

  const handleStartLinkedAnalysis = () => {
    setLinkageMode('existing');
    setSelectedPatientId(patient.id);
    navigate('/studio/upload');
  };

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: 'Patient Records', to: '/patients' },
        { label: patient.id },
      ]}
    >
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-md">
        <div className="flex flex-wrap items-center gap-sm">
          <h1 className="font-headline text-headline-lg font-mono text-on-surface">{patient.id}</h1>
          <StatusBadge
            tone={patient.status === 'Active' ? 'success' : 'neutral'}
            label={patient.status}
          />
          <span className="px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant font-label text-label-md">
            Pseudonymous Research Profile
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <button
            type="button"
            onClick={() => toggleArchivePatient(patient.id)}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <Archive className="w-4 h-4" aria-hidden="true" />
            {patient.status === 'Active' ? 'Archive' : 'Restore'}
          </button>
          <Link
            to={`/patients/${patient.id}/edit`}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <Pencil className="w-4 h-4" aria-hidden="true" />
            Edit Patient
          </Link>
          <button
            type="button"
            onClick={handleStartLinkedAnalysis}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ScanLine className="w-4 h-4" aria-hidden="true" />
            New Linked Analysis
          </button>
        </div>
      </div>

      {/* Metadata & Notes Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm">
          <h2 className="font-title text-title-md text-on-surface">Research Metadata</h2>
          <dl className="grid grid-cols-2 gap-y-xs text-body-sm">
            <dt className="text-text-muted">Age Band</dt>
            <dd className="text-on-surface font-medium tabular-nums">{patient.ageBand}</dd>
            <dt className="text-text-muted">Sex</dt>
            <dd className="text-on-surface font-medium">{patient.sex}</dd>
            <dt className="text-text-muted">Cohort</dt>
            <dd className="text-on-surface font-medium">{patient.cohort ?? 'Unassigned'}</dd>
            <dt className="text-text-muted">Created</dt>
            <dd className="font-mono text-mono-sm text-on-surface tabular-nums">{patient.createdAt}</dd>
            <dt className="text-text-muted">Last Updated</dt>
            <dd className="font-mono text-mono-sm text-on-surface tabular-nums">{patient.lastUpdated}</dd>
            <dt className="text-text-muted">Linked Runs</dt>
            <dd className="font-mono text-mono-sm text-on-surface tabular-nums">
              {Math.max(patient.priorAnalyses, linkedAnalyses.length)}
            </dd>
          </dl>
        </article>

        <article className="lg:col-span-2 bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm">
          <h2 className="font-title text-title-md text-on-surface">Research Notes</h2>
          <p className="font-body text-body-md text-on-surface-variant leading-relaxed">
            {patient.notes || 'No research notes recorded for this pseudonymous profile.'}
          </p>
          <p className="mt-auto pt-sm border-t border-outline font-body text-body-sm text-text-muted">
            Only de-identified, pseudonymous study metadata is stored in this demonstration workspace.
          </p>
        </article>
      </div>

      {/* Linked Analysis Timeline */}
      <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
        <div className="p-lg border-b border-outline flex items-center justify-between gap-sm">
          <div>
            <h2 className="font-title text-title-lg text-on-surface">Analysis Timeline & Radiographs</h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              Diagnostic runs linked to {patient.id} in the current session.
            </p>
          </div>
          <Link
            to="/history"
            className="font-label text-label-md text-primary hover:underline"
          >
            View All History
          </Link>
        </div>

        {linkedAnalyses.length === 0 ? (
          <div className="p-lg text-center flex flex-col items-center gap-sm">
            <p className="font-body text-body-sm text-on-surface-variant">
              No in-session runs are currently bound to {patient.id}. Launch a linked analysis in the AI Diagnostic Studio to populate this timeline.
            </p>
            <button
              type="button"
              onClick={handleStartLinkedAnalysis}
              className="min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              Launch Studio for {patient.id}
            </button>
          </div>
        ) : (
          <div className="divide-y divide-outline">
            {linkedAnalyses.map((run) => {
              const primaryPred = Object.values(run.predictions)[0];
              return (
                <div
                  key={run.request_id}
                  className="p-md lg:px-lg flex flex-col sm:flex-row sm:items-center justify-between gap-sm hover:bg-surface-muted/40"
                >
                  <div className="flex flex-col gap-micro">
                    <div className="flex flex-wrap items-center gap-xs">
                      <Link
                        to={`/results/${run.request_id}`}
                        className="font-mono text-mono-sm font-semibold text-primary hover:underline"
                      >
                        {run.request_id}
                      </Link>
                      <StatusBadge
                        tone={
                          run.status === 'success'
                            ? 'success'
                            : run.status === 'partial_success'
                              ? 'warning'
                              : 'error'
                        }
                        label={run.status.replace('_', ' ')}
                      />
                      <span className="px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant font-label text-label-md capitalize">
                        {run.mode}
                      </span>
                    </div>
                    <p className="font-body text-body-sm text-on-surface-variant tabular-nums">
                      {run.timestamp_utc.replace('T', ' ').slice(0, 16)} UTC ·{' '}
                      {primaryPred
                        ? `${primaryPred.architecture}: ${primaryPred.predicted_class} (${((primaryPred.pneumonia_probability ?? 0) * 100).toFixed(1)}% raw score)`
                        : 'Blocked prior to diagnostic inference'}
                    </p>
                  </div>

                  <div className="flex items-center gap-xs shrink-0">
                    <Link
                      to={`/results/${run.request_id}`}
                      className="inline-flex items-center gap-xs min-h-9 px-sm py-micro rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                    >
                      Inspect Results
                    </Link>
                    <Link
                      to="/reports"
                      className="inline-flex items-center gap-xs min-h-9 px-sm py-micro rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-md"
                    >
                      <FileText className="w-3.5 h-3.5" aria-hidden="true" />
                      Reports
                    </Link>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </AppShell>
  );
}
