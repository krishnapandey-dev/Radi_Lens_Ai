import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  Archive,
  Eye,
  FolderPlus,
  Loader2,
  Pencil,
  Search,
  Trash2,
  UserPlus,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import {
  ApiError,
  deleteBackendPatient,
  listBackendPatients,
  updateBackendPatient,
} from '../../services/apiClient';

type StatusFilter = 'All' | 'Active' | 'Archived';
type SortOption = 'updated_at' | 'analysis_count' | 'patient_id';

export function PatientRegistryPage() {
  const { user } = useAuth();
  const queryClient = useQueryClient();
  const [searchParams] = useSearchParams();
  const [searchQuery, setSearchQuery] = useState(searchParams.get('q') ?? '');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('All');
  const [sortBy, setSortBy] = useState<SortOption>('updated_at');
  const [pageOffset, setPageOffset] = useState(0);
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const pageSize = 20;

  const patientsQuery = useQuery({
    queryKey: ['patients', user?.id, searchQuery, statusFilter, sortBy, pageOffset],
    queryFn: ({ signal }) =>
      listBackendPatients({
        search: searchQuery,
        status: statusFilter,
        sortBy,
        sortOrder: sortBy === 'patient_id' ? 'asc' : 'desc',
        limit: pageSize,
        offset: pageOffset,
        signal,
      }),
    enabled: Boolean(user?.id),
  });

  const archiveMutation = useMutation({
    mutationFn: (params: { patientId: string; nextStatus: 'Active' | 'Archived' }) =>
      updateBackendPatient(params.patientId, { status: params.nextStatus }),
    onSuccess: () => {
      setActionError(null);
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
    onError: (err: unknown) => {
      setActionError(err instanceof ApiError ? err.detail : 'Failed to update patient status.');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (patientId: string) => deleteBackendPatient(patientId),
    onSuccess: () => {
      setDeleteTargetId(null);
      setActionError(null);
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
    },
    onError: (err: unknown) => {
      setDeleteTargetId(null);
      setActionError(
        err instanceof ApiError
          ? err.detail
          : 'Failed to delete patient record.',
      );
    },
  });

  const items = patientsQuery.data?.items ?? [];
  const total = patientsQuery.data?.total ?? 0;
  const deleteTargetPatient = deleteTargetId
    ? items.find((p) => p.patient_id === deleteTargetId) ?? null
    : null;

  return (
    <AppShell breadcrumbs={[{ label: 'Workspace', to: '/dashboard' }, { label: 'Patients' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Patients</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Manage patient records and linked chest X-ray analyses.
          </p>
        </div>

        <Link
          to="/patients/new"
          className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg self-start"
        >
          <UserPlus className="w-4 h-4" aria-hidden="true" />
          New Patient
        </Link>
      </div>

      {/* Filters & Search */}
      <section className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-md">
        <div className="relative flex-1 max-w-md">
          <Search
            className="w-4 h-4 text-text-muted absolute left-sm top-1/2 -translate-y-1/2"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPageOffset(0);
            }}
            placeholder="Search by patient name or ID..."
            aria-label="Search patients"
            className="w-full min-h-10 pl-9 pr-sm py-xs rounded-sm border border-outline bg-surface text-body-md text-on-surface focus:outline-none focus:border-primary"
          />
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <div className="inline-flex rounded-sm border border-outline bg-surface p-micro" role="group" aria-label="Status filter">
            {(['All', 'Active', 'Archived'] as StatusFilter[]).map((status) => (
              <button
                key={status}
                type="button"
                onClick={() => {
                  setStatusFilter(status);
                  setPageOffset(0);
                }}
                className={`px-sm py-micro rounded-xs font-label text-label-md ${
                  statusFilter === status
                    ? 'bg-primary text-on-primary'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {status}
              </button>
            ))}
          </div>

          <select
            aria-label="Sort patients"
            value={sortBy}
            onChange={(e) => {
              setSortBy(e.target.value as SortOption);
              setPageOffset(0);
            }}
            className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface font-body text-body-sm text-on-surface"
          >
            <option value="updated_at">Sort: Last Updated</option>
            <option value="analysis_count">Sort: Prior Analyses</option>
            <option value="patient_id">Sort: Patient ID</option>
          </select>
        </div>
      </section>

      {actionError && (
        <div className="p-sm rounded-sm bg-error-container/60 border border-error/40 text-on-error-container text-body-sm flex items-center gap-xs" role="alert">
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{actionError}</span>
        </div>
      )}

      {patientsQuery.isLoading ? (
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading patient registry...</span>
        </section>
      ) : patientsQuery.isError ? (
        <section className="bg-error-container/40 border border-error/40 rounded-md p-lg text-on-error-container flex items-center justify-between">
          <span>Failed to load patient records.</span>
          <button
            type="button"
            onClick={() => void patientsQuery.refetch()}
            className="px-sm py-micro rounded-sm border border-on-error-container/40 font-label text-label-md"
          >
            Retry
          </button>
        </section>
      ) : items.length === 0 ? (
        <section className="bg-surface-card border border-outline rounded-md p-2xl shadow-sm flex flex-col items-center text-center gap-sm">
          <div className="w-12 h-12 rounded-full bg-surface-muted flex items-center justify-center text-primary">
            <FolderPlus className="w-6 h-6" aria-hidden="true" />
          </div>
          <h2 className="font-title text-title-lg text-on-surface">No patients found</h2>
          <p className="font-body text-body-sm text-on-surface-variant max-w-md">
            Add a patient record to link chest X-ray analyses over time, or adjust your active filters.
          </p>
          <Link
            to="/patients/new"
            className="mt-xs inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <UserPlus className="w-4 h-4" aria-hidden="true" />
            New Patient
          </Link>
        </section>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-outline bg-surface font-label text-label-md text-text-muted">
                <th className="py-sm px-md">Patient</th>
                <th className="py-sm px-md">Age</th>
                <th className="py-sm px-md">Gender</th>
                <th className="py-sm px-md">Analyses</th>
                <th className="py-sm px-md">Status</th>
                <th className="py-sm px-md">Last Updated</th>
                <th className="py-sm px-md text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline font-body text-body-sm">
              {items.map((patient) => {
                const displayName = patient.full_name?.trim() || 'Name not recorded';
                const ageDisplay =
                  patient.age_years !== null && patient.age_years !== undefined
                    ? `${patient.age_years} yrs`
                    : patient.age_band && patient.age_band !== 'Unspecified'
                      ? patient.age_band
                      : '—';
                const genderDisplay =
                  patient.gender && patient.gender !== 'Unspecified'
                    ? patient.gender
                    : patient.sex === 'F'
                      ? 'Female'
                      : patient.sex === 'M'
                        ? 'Male'
                        : 'Unspecified';
                return (
                <tr key={patient.patient_id} className="hover:bg-surface-muted/40">
                  <td className="py-sm px-md">
                    <Link to={`/patients/${patient.patient_id}`} className="font-medium text-primary hover:underline block">
                      {displayName}
                    </Link>
                    <span className="font-mono text-xs text-text-muted">{patient.patient_id}</span>
                  </td>
                  <td className="py-sm px-md text-on-surface-variant tabular-nums">
                    {ageDisplay}
                  </td>
                  <td className="py-sm px-md text-on-surface-variant">
                    {genderDisplay}
                  </td>
                  <td className="py-sm px-md tabular-nums font-medium text-on-surface">
                    {patient.analysis_count}
                  </td>
                  <td className="py-sm px-md">
                    <StatusBadge
                      tone={patient.status === 'Active' ? 'success' : 'neutral'}
                      label={patient.status}
                    />
                  </td>
                  <td className="py-sm px-md tabular-nums text-text-muted">
                    {patient.updated_at.slice(0, 10)}
                  </td>
                  <td className="py-sm px-md">
                    <div className="flex items-center justify-end gap-xs">
                      <Link
                        to={`/patients/${patient.patient_id}`}
                        aria-label={`View ${patient.patient_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted"
                      >
                        <Eye className="w-4 h-4" aria-hidden="true" />
                      </Link>
                      <Link
                        to={`/patients/${patient.patient_id}/edit`}
                        aria-label={`Edit ${patient.patient_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-primary hover:bg-surface-muted"
                      >
                        <Pencil className="w-4 h-4" aria-hidden="true" />
                      </Link>
                      <button
                        type="button"
                        disabled={archiveMutation.isPending}
                        onClick={() =>
                          archiveMutation.mutate({
                            patientId: patient.patient_id,
                            nextStatus: patient.status === 'Active' ? 'Archived' : 'Active',
                          })
                        }
                        aria-label={patient.status === 'Active' ? `Archive ${patient.patient_id}` : `Restore ${patient.patient_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-warning hover:bg-surface-muted"
                      >
                        <Archive className="w-4 h-4" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setDeleteTargetId(patient.patient_id)}
                        aria-label={`Delete ${patient.patient_id}`}
                        className="p-micro rounded-xs text-on-surface-variant hover:text-error hover:bg-surface-muted"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                      </button>
                    </div>
                  </td>
                </tr>
                );
              })}
            </tbody>
          </table>

          {total > pageSize && (
            <div className="p-sm border-t border-outline flex items-center justify-between text-body-sm text-text-muted">
              <span>
                Showing {pageOffset + 1}–{Math.min(pageOffset + pageSize, total)} of {total}
              </span>
              <div className="flex items-center gap-xs">
                <button
                  type="button"
                  disabled={pageOffset === 0}
                  onClick={() => setPageOffset((o) => Math.max(0, o - pageSize))}
                  className="px-sm py-micro rounded-sm border border-outline disabled:opacity-50"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={pageOffset + pageSize >= total}
                  onClick={() => setPageOffset((o) => o + pageSize)}
                  className="px-sm py-micro rounded-sm border border-outline disabled:opacity-50"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Delete Confirmation */}
      {deleteTargetId && (
        <div
          className="fixed inset-0 z-50 bg-on-surface/40 flex items-center justify-center p-md"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-patient-title"
        >
          <div className="bg-surface-card border border-outline rounded-md p-lg max-w-md w-full shadow-lg space-y-md">
            <h2 id="delete-patient-title" className="font-title text-title-lg text-on-surface">
              Delete {deleteTargetPatient?.full_name?.trim() || deleteTargetId}?
            </h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              This permanently removes this patient record ({deleteTargetId}). Patients with linked analyses cannot be deleted and can be archived instead.
            </p>
            <div className="flex justify-end gap-sm">
              <button
                type="button"
                onClick={() => setDeleteTargetId(null)}
                className="min-h-10 px-md py-xs rounded-sm border border-outline text-on-surface font-label text-label-md"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleteMutation.isPending}
                onClick={() => deleteMutation.mutate(deleteTargetId)}
                className="min-h-10 px-md py-xs rounded-sm bg-error text-on-error font-label text-label-md"
              >
                {deleteMutation.isPending ? 'Deleting...' : 'Confirm Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </AppShell>
  );
}
