import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, Loader2, Save } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { useAuth } from '../../context/AuthContext';
import {
  ApiError,
  createBackendPatient,
  getBackendPatient,
  updateBackendPatient,
} from '../../services/apiClient';


export function PatientFormPage() {
  const { patientId } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const isEdit = Boolean(patientId);

  const patientQuery = useQuery({
    queryKey: ['patient', user?.id, patientId],
    queryFn: ({ signal }) => getBackendPatient(patientId as string, signal),
    enabled: Boolean(user?.id && isEdit && patientId),
  });

  const [fullName, setFullName] = useState('');
  const [ageYears, setAgeYears] = useState('');
  const [gender, setGender] = useState<'Female' | 'Male' | 'Other' | 'Unspecified'>('Unspecified');
  const [cohort, setCohort] = useState('');
  const [notes, setNotes] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (patientQuery.data) {
      setFullName(patientQuery.data.full_name ?? '');
      setAgeYears(
        patientQuery.data.age_years !== null && patientQuery.data.age_years !== undefined
          ? String(patientQuery.data.age_years)
          : '',
      );
      setGender(patientQuery.data.gender ?? 'Unspecified');
      setCohort(patientQuery.data.cohort ?? '');
      setNotes(patientQuery.data.notes);
    }
  }, [patientQuery.data]);

  const saveMutation = useMutation({
    mutationFn: async () => {
      const parsedAge = ageYears.trim() ? Number(ageYears.trim()) : null;
      const ageBand = parsedAge !== null && !Number.isNaN(parsedAge) ? `${parsedAge} yrs` : 'Unspecified';
      const sex = gender === 'Female' ? 'F' : gender === 'Male' ? 'M' : 'Unspecified';
      if (isEdit && patientId) {
        return updateBackendPatient(patientId, {
          full_name: fullName.trim() || null,
          age_years: parsedAge !== null && !Number.isNaN(parsedAge) ? parsedAge : null,
          gender,
          age_band: ageBand,
          sex,
          cohort: cohort.trim() || null,
          notes: notes.trim(),
        });
      }
      return createBackendPatient({
        full_name: fullName.trim() || null,
        age_years: parsedAge !== null && !Number.isNaN(parsedAge) ? parsedAge : null,
        gender,
        age_band: ageBand,
        sex,
        cohort: cohort.trim() || null,
        notes: notes.trim(),
      });
    },
    onSuccess: (saved) => {
      setFormError(null);
      void queryClient.invalidateQueries({ queryKey: ['patients'] });
      void queryClient.invalidateQueries({ queryKey: ['patient', user?.id, saved.patient_id] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
      navigate(`/patients/${saved.patient_id}`);
    },
    onError: (err: unknown) => {
      setFormError(err instanceof ApiError ? err.detail : 'Failed to save patient record.');
    },
  });

  if (isEdit && patientQuery.isLoading) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Patient Records', to: '/patients' },
          { label: 'Edit Patient' },
        ]}
      >
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading patient record...</span>
        </div>
      </AppShell>
    );
  }

  if (isEdit && (patientQuery.isError || !patientQuery.data)) {
    return (
      <AppShell
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Patient Records', to: '/patients' },
          { label: 'Edit Patient' },
        ]}
      >
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm flex flex-col items-start gap-sm">
          <h1 className="font-headline text-headline-md text-on-surface">
            Patient record {patientId} not found
          </h1>
          <Link
            to="/patients"
            className="min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg inline-flex items-center"
          >
            Back to Registry
          </Link>
        </section>
      </AppShell>
    );
  }

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (saveMutation.isPending) return;
    if (!fullName.trim()) {
      setFormError('Please enter the patient name.');
      return;
    }
    if (ageYears.trim()) {
      const parsed = Number(ageYears.trim());
      if (Number.isNaN(parsed) || !Number.isInteger(parsed) || parsed < 0 || parsed > 130) {
        setFormError('Please enter a valid whole-number age between 0 and 130.');
        return;
      }
    }
    setFormError(null);
    saveMutation.mutate();
  };

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Patients', to: '/patients' },
        { label: isEdit ? `Edit ${fullName || patientId}` : 'New Patient' },
      ]}
    >
      <div>
        <h1 className="font-headline text-headline-lg text-on-surface">
          {isEdit ? `Edit Patient ${fullName || patientId}` : 'New Patient'}
        </h1>
        <p className="font-body text-body-sm text-on-surface-variant">
          A unique Patient ID is generated automatically.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="bg-surface-card border border-outline rounded-md p-lg shadow-sm max-w-2xl space-y-md"
      >
        {formError && (
          <div className="p-sm rounded-sm bg-error-container text-on-error-container text-body-sm flex items-center gap-xs" role="alert">
            <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{formError}</span>
          </div>
        )}

        <label className="flex flex-col gap-micro">
          <span className="font-label text-label-md text-on-surface">Patient Name</span>
          <input
            type="text"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
            placeholder="e.g., Rohan Sharma"
            className="w-full min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-body-sm"
          />
        </label>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-md">
          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">Age (years)</span>
            <input
              type="number"
              min={0}
              max={130}
              value={ageYears}
              onChange={(e) => setAgeYears(e.target.value)}
              placeholder="45"
              className="w-full min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-body-sm"
            />
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">Gender</span>
            <select
              value={gender}
              onChange={(e) => setGender(e.target.value as 'Female' | 'Male' | 'Other' | 'Unspecified')}
              className="w-full min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-body-sm"
            >
              <option value="Unspecified">Unspecified</option>
              <option value="Female">Female</option>
              <option value="Male">Male</option>
              <option value="Other">Other</option>
            </select>
          </label>
        </div>

        <label className="flex flex-col gap-micro">
          <span className="font-label text-label-md text-on-surface">Research Cohort</span>
          <input
            type="text"
            value={cohort}
            onChange={(e) => setCohort(e.target.value)}
            placeholder="Thoracic-Eval-A"
            className="w-full min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-body-sm"
          />
        </label>

        <label className="flex flex-col gap-micro">
          <span className="font-label text-label-md text-on-surface">De-Identified Notes</span>
          <textarea
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            className="w-full p-sm rounded-sm border border-outline bg-surface text-body-sm"
          />
        </label>

        <div className="flex items-center justify-end gap-sm pt-sm border-t border-outline">
          <Link
            to="/patients"
            className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface font-label text-label-md inline-flex items-center"
          >
            Cancel
          </Link>
          <button
            type="submit"
            disabled={saveMutation.isPending}
            className="inline-flex items-center gap-xs min-h-10 px-lg py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
          >
            <Save className="w-4 h-4" aria-hidden="true" />
            <span>{saveMutation.isPending ? 'Saving...' : isEdit ? 'Save Changes' : 'Create Patient'}</span>
          </button>
        </div>
      </form>
    </AppShell>
  );
}
