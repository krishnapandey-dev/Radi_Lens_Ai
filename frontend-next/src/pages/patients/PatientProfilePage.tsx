import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Archive, ArrowLeft, Loader2, Pencil, ScanLine } from 'lucide-react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import { useStudio } from '../../context/StudioContext';
import {
  ApiError,
  getBackendPatient,
  listPatientAnalyses,
  updateBackendPatient,
} from '../../services/apiClient';

export function PatientProfilePage() {
  const { patientId = '' } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const { setLinkageMode, setSelectedPatientId } = useStudio();

  const patientQuery = useQuery({
    queryKey: ['patient', user?.id, patientId],
    queryFn: ({ signal }) => getBackendPatient(patientId, signal),
    enabled: Boolean(user?.id && patientId),
    retry: (count, err) => !(err instanceof ApiError && err.status === 404) && count < 2,
  });

  const analysesQuery = useQuery({
    queryKey: ['patient-analyses', user?.id, patientId],
    queryFn: ({ signal }) => listPatientAnalyses(patientId, { limit: 50, offset: 0, signal }),
    enabled: Boolean(user?.id && patientId && patientQuery.data),
  });

  const archiveMutation = useMutation({
    mutationFn: (nextStatus: 'Active' | 'Archived') =>
      updateBackendPatient(patientId, { status: nextStatus }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['patient', user?.id, patientId] });
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
  });

  if (patientQuery.isLoading) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Patient Records', to: '/patients' },
          { label: patientId },
        ]}
      >
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading patient profile {patientId}...</span>
        </div>
      </AppShell>
    );
  }

  const patient = patientQuery.data;
  if (!patient || patientQuery.isError) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Patient Records', to: '/patients' },
          { label: patientId || 'Not Found' },
        ]}
      >
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm flex flex-col items-start gap-md">
          <StatusBadge tone="warning" label="Record Not Found" />
          <h1 className="font-headline text-headline-md text-on-surface">
            Patient record {patientId} was not found
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            This patient record may have been deleted or does not belong to your workspace.
          </p>
          <Link
            to="/patients"
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            Return to Patients
          </Link>
        </section>
      </AppShell>
    );
  }

  const linkedAnalyses = analysesQuery.data?.items ?? [];

  const handleStartLinkedAnalysis = () => {
    setLinkageMode('existing');
    setSelectedPatientId(patient.patient_id);
    navigate('/studio/upload');
  };

  const displayName = patient.full_name?.trim() || 'Name not recorded';
  const ageDisplay =
    patient.age_years !== null && patient.age_years !== undefined
      ? `${patient.age_years} yrs`
      : patient.age_band && patient.age_band !== 'Unspecified'
        ? patient.age_band
        : 'Not recorded';
  const genderDisplay =
    patient.gender && patient.gender !== 'Unspecified'
      ? patient.gender
      : patient.sex === 'F'
        ? 'Female'
        : patient.sex === 'M'
          ? 'Male'
          : 'Unspecified';

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Patients', to: '/patients' },
        { label: patient.full_name?.trim() || patient.patient_id },
      ]}
    >
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-md">
        <div className="flex flex-wrap items-center gap-sm">
          <h1 className="font-headline text-headline-lg text-on-surface">{displayName}</h1>
          <StatusBadge
            tone={patient.status === 'Active' ? 'success' : 'neutral'}
            label={patient.status}
          />
          <span className="px-xs py-micro rounded-full bg-surface-muted text-on-surface-variant font-mono text-xs">
            ID: {patient.patient_id}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <button
            type="button"
            disabled={archiveMutation.isPending}
            onClick={() =>
              archiveMutation.mutate(patient.status === 'Active' ? 'Archived' : 'Active')
            }
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <Archive className="w-4 h-4" aria-hidden="true" />
            {patient.status === 'Active' ? 'Archive' : 'Restore'}
          </button>
          <Link
            to={`/patients/${patient.patient_id}/edit`}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
          >
            <Pencil className="w-4 h-4" aria-hidden="true" />
            Edit
          </Link>
          <button
            type="button"
            onClick={handleStartLinkedAnalysis}
            className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <ScanLine className="w-4 h-4" aria-hidden="true" />
            Start Linked Analysis
          </button>
        </div>
      </div>

      {/* Metadata Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-md">
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Age</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">{ageDisplay}</span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Gender</span>
          <span className="font-title text-title-lg text-on-surface">{genderDisplay}</span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Cohort</span>
          <span className="font-title text-title-lg text-on-surface">{patient.cohort ?? 'General'}</span>
        </article>
        <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
          <span className="font-label text-label-md text-text-muted block">Total Analyses</span>
          <span className="font-title text-title-lg text-on-surface tabular-nums">
            {patient.analysis_count}
          </span>
        </article>
      </section>

      {patient.notes && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm">
          <h2 className="font-title text-title-md text-on-surface mb-xs">Research Notes</h2>
          <p className="font-body text-body-sm text-on-surface-variant">{patient.notes}</p>
        </section>
      )}

      {/* Linked Analysis History */}
      <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-md">
        <h2 className="font-title text-title-lg text-on-surface">Associated Analysis History</h2>
        {analysesQuery.isLoading ? (
          <p className="text-body-sm text-text-muted">Loading linked analyses...</p>
        ) : linkedAnalyses.length === 0 ? (
          <p className="text-body-sm text-text-muted">
            No analyses linked to {patient.patient_id} yet.
          </p>
        ) : (
          <div className="divide-y divide-outline">
            {linkedAnalyses.map((run) => (
              <div key={run.analysis_id} className="py-sm flex items-center justify-between gap-sm">
                <div>
                  <Link
                    to={`/results/${run.analysis_id}`}
                    className="font-mono text-mono-sm text-primary hover:underline font-medium"
                  >
                    {run.analysis_id}
                  </Link>
                  <p className="text-xs text-text-muted">
                    {run.submitted_at.slice(0, 16).replace('T', ' ')} UTC
                  </p>
                </div>
                <StatusBadge
                  tone={
                    run.job_status === 'completed'
                      ? 'success'
                      : run.job_status === 'partial_success'
                        ? 'warning'
                        : run.job_status === 'failed'
                          ? 'error'
                          : 'neutral'
                  }
                  label={run.job_status.replace('_', ' ')}
                />
              </div>
            ))}
          </div>
        )}
      </section>
    </AppShell>
  );
}
