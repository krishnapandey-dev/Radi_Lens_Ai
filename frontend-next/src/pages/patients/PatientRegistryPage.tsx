import {
  Archive,
  Eye,
  FolderPlus,
  Pencil,
  Search,
  Trash2,
  UserPlus,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';

type ViewPreviewState = 'populated' | 'empty' | 'loading';
type StatusFilter = 'All' | 'Active' | 'Archived';
type SortOption = 'updated' | 'analyses' | 'id';

export function PatientRegistryPage() {
  const { patients, analyses, toggleArchivePatient, deletePatient } = useStudio();
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('All');
  const [sortBy, setSortBy] = useState<SortOption>('updated');
  const [viewMode, setViewMode] = useState<ViewPreviewState>('populated');
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);

  const analysisCountsByPatient = useMemo(() => {
    const counts: Record<string, number> = {};
    Object.values(analyses).forEach((item) => {
      if (item.patient_id) {
        counts[item.patient_id] = (counts[item.patient_id] ?? 0) + 1;
      }
    });
    return counts;
  }, [analyses]);

  const filteredPatients = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return patients
      .filter((p) => {
        if (statusFilter !== 'All' && p.status !== statusFilter) return false;
        if (!q) return true;
        return (
          p.id.toLowerCase().includes(q) ||
          (p.cohort ?? '').toLowerCase().includes(q) ||
          p.notes.toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        if (sortBy === 'id') return a.id.localeCompare(b.id);
        if (sortBy === 'analyses') {
          const countA = Math.max(a.priorAnalyses, analysisCountsByPatient[a.id] ?? 0);
          const countB = Math.max(b.priorAnalyses, analysisCountsByPatient[b.id] ?? 0);
          return countB - countA;
        }
        return b.lastUpdated.localeCompare(a.lastUpdated);
      });
  }, [patients, searchQuery, statusFilter, sortBy, analysisCountsByPatient]);

  const showEmpty = viewMode === 'empty' || (viewMode === 'populated' && filteredPatients.length === 0);

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Patient Records' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">Patient Registry</h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Pseudonymous research cohorts and linked chest radiograph histories (in-memory demo state).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-xs">
          <div
            className="inline-flex rounded-sm border border-outline bg-surface-card p-micro"
            role="group"
            aria-label="Registry view state preview"
          >
            {(['populated', 'empty', 'loading'] as ViewPreviewState[]).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setViewMode(mode)}
                className={`px-sm py-micro rounded-xs font-label text-label-md capitalize ${
                  viewMode === mode
                    ? 'bg-primary-container text-on-primary-container'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {mode}
              </button>
            ))}
          </div>

          <Link
            to="/patients/new"
            className="inline-flex items-center justify-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <UserPlus className="w-4 h-4" aria-hidden="true" />
            New Patient Record
          </Link>
        </div>
      </div>

      {/* Filter & Search Bar */}
      <section className="bg-surface-card border border-outline rounded-md p-md shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-sm">
        <div className="relative flex-1 max-w-md">
          <Search
            className="w-4 h-4 text-text-muted absolute left-sm top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search pseudonymous ID (e.g. PT-0492) or cohort…"
            aria-label="Search patient records"
            className="w-full min-h-10 pl-xl pr-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <label className="flex items-center gap-xs font-label text-label-md text-on-surface-variant">
            Status
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="All">All Statuses</option>
              <option value="Active">Active</option>
              <option value="Archived">Archived</option>
            </select>
          </label>

          <label className="flex items-center gap-xs font-label text-label-md text-on-surface-variant">
            Sort
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortOption)}
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
            >
              <option value="updated">Last Updated</option>
              <option value="analyses">Analysis Count</option>
              <option value="id">Patient ID (A–Z)</option>
            </select>
          </label>
        </div>
      </section>

      {/* Loading Skeleton */}
      {viewMode === 'loading' && (
        <section
          aria-label="Loading patient records"
          className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm"
        >
          {[1, 2, 3, 4].map((row) => (
            <div key={row} className="h-12 rounded-sm bg-surface-muted animate-pulse" />
          ))}
        </section>
      )}

      {/* Empty State */}
      {viewMode !== 'loading' && showEmpty && (
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm text-center flex flex-col items-center gap-sm">
          <div className="w-12 h-12 rounded-full bg-surface-muted text-text-muted flex items-center justify-center">
            <FolderPlus className="w-6 h-6" aria-hidden="true" />
          </div>
          <h2 className="font-title text-title-lg text-on-surface">No patient records match your filter</h2>
          <p className="font-body text-body-sm text-on-surface-variant max-w-md">
            Create a pseudonymous patient cohort record or clear your search/status filters to view existing demo records.
          </p>
          <div className="flex flex-wrap justify-center gap-sm pt-xs">
            {searchQuery || statusFilter !== 'All' || viewMode === 'empty' ? (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery('');
                  setStatusFilter('All');
                  setViewMode('populated');
                }}
                className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                Reset View & Filters
              </button>
            ) : null}
            <Link
              to="/patients/new"
              className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              <UserPlus className="w-4 h-4" aria-hidden="true" />
              Create Patient Record
            </Link>
          </div>
        </section>
      )}

      {/* Populated Table */}
      {viewMode === 'populated' && filteredPatients.length > 0 && (
        <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-outline bg-surface">
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Pseudonymous ID
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Cohort
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Age / Sex
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Analyses
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Last Updated
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant">
                    Status
                  </th>
                  <th className="px-md py-sm font-label text-label-md text-on-surface-variant text-right">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline font-body text-body-sm">
                {filteredPatients.map((patient) => {
                  const linkedRuns = Math.max(
                    patient.priorAnalyses,
                    analysisCountsByPatient[patient.id] ?? 0,
                  );
                  return (
                    <tr key={patient.id} className="hover:bg-surface-muted/40">
                      <td className="px-md py-sm">
                        <Link
                          to={`/patients/${patient.id}`}
                          className="font-mono text-mono-sm font-semibold text-primary hover:underline"
                        >
                          {patient.id}
                        </Link>
                        <p className="font-body text-body-sm text-text-muted truncate max-w-[220px]">
                          {patient.notes}
                        </p>
                      </td>
                      <td className="px-md py-sm text-on-surface-variant">
                        {patient.cohort ?? 'Unassigned'}
                      </td>
                      <td className="px-md py-sm text-on-surface tabular-nums">
                        {patient.ageBand} · {patient.sex}
                      </td>
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface tabular-nums">
                        {linkedRuns}
                      </td>
                      <td className="px-md py-sm font-mono text-mono-sm text-on-surface-variant tabular-nums">
                        {patient.lastUpdated}
                      </td>
                      <td className="px-md py-sm">
                        <StatusBadge
                          tone={patient.status === 'Active' ? 'success' : 'neutral'}
                          label={patient.status}
                        />
                      </td>
                      <td className="px-md py-sm">
                        <div className="flex items-center justify-end gap-xs">
                          <Link
                            to={`/patients/${patient.id}`}
                            title="View profile"
                            aria-label={`View ${patient.id}`}
                            className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted"
                          >
                            <Eye className="w-4 h-4" aria-hidden="true" />
                          </Link>
                          <Link
                            to={`/patients/${patient.id}/edit`}
                            title="Edit patient"
                            aria-label={`Edit ${patient.id}`}
                            className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted"
                          >
                            <Pencil className="w-4 h-4" aria-hidden="true" />
                          </Link>
                          <button
                            type="button"
                            onClick={() => toggleArchivePatient(patient.id)}
                            title={patient.status === 'Active' ? 'Archive patient' : 'Restore patient'}
                            aria-label={
                              patient.status === 'Active'
                                ? `Archive ${patient.id}`
                                : `Restore ${patient.id}`
                            }
                            className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted"
                          >
                            <Archive className="w-4 h-4" aria-hidden="true" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteTargetId(patient.id)}
                            title="Delete patient"
                            aria-label={`Delete ${patient.id}`}
                            className="inline-flex items-center justify-center w-9 h-9 rounded-sm border border-outline bg-surface-card text-error hover:bg-error-container"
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
          </div>
        </section>
      )}

      {/* Explicit Delete Confirmation Modal */}
      {deleteTargetId && (
        <div className="fixed inset-0 z-50 bg-on-surface/50 flex items-center justify-center p-md">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-patient-title"
            className="bg-surface-card border border-outline rounded-md max-w-md w-full p-lg shadow-lg flex flex-col gap-md"
          >
            <h2 id="delete-patient-title" className="font-title text-title-lg text-on-surface">
              Delete Patient Record {deleteTargetId}?
            </h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              This removes the pseudonymous patient record from the current in-memory demonstration session. Linked analyses remain inspectable in Analysis History as unlinked runs.
            </p>
            <div className="flex justify-end gap-sm">
              <button
                type="button"
                onClick={() => setDeleteTargetId(null)}
                className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  deletePatient(deleteTargetId);
                  setDeleteTargetId(null);
                }}
                className="min-h-10 px-md py-xs rounded-sm bg-error text-on-error hover:bg-error/90 font-label text-label-lg"
              >
                Delete Record
              </button>
            </div>
          </div>
        </div>
      )}
    </AppShell>
  );
}
