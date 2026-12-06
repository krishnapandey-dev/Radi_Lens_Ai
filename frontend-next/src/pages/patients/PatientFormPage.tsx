import { AlertCircle, Save } from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { useStudio } from '../../context/StudioContext';
import type { MockPatientRecord } from '../../types/radiology';

const AGE_BANDS = ['18–29', '30–39', '40–49', '50–59', '60–69', '70+', 'Unspecified'];

export function PatientFormPage() {
  const { patientId } = useParams();
  const navigate = useNavigate();
  const { patients, addPatient, updatePatient } = useStudio();

  const existing = patientId ? patients.find((p) => p.id === patientId) : undefined;
  const isEdit = Boolean(patientId);

  const [idValue, setIdValue] = useState(existing?.id ?? `PT-0${500 + patients.length}`);
  const [ageBand, setAgeBand] = useState(existing?.ageBand ?? '40–49');
  const [sex, setSex] = useState<MockPatientRecord['sex']>(existing?.sex ?? 'Unspecified');
  const [cohort, setCohort] = useState(existing?.cohort ?? 'Thoracic-Eval-A');
  const [notes, setNotes] = useState(existing?.notes ?? '');
  const [formError, setFormError] = useState<string | null>(null);

  if (isEdit && !existing) {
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
    const normalizedId = idValue.trim().toUpperCase();
    if (!/^[A-Z]{2,4}-\d{3,6}$/.test(normalizedId)) {
      setFormError('Use a pseudonymous identifier such as PT-0501 (2–4 uppercase letters, hyphen, 3–6 digits).');
      return;
    }

    if (!isEdit && patients.some((p) => p.id.toUpperCase() === normalizedId)) {
      setFormError(`Patient identifier ${normalizedId} already exists in the registry.`);
      return;
    }

    setFormError(null);
    if (isEdit && existing) {
      updatePatient(existing.id, {
        ageBand,
        sex,
        cohort: cohort.trim() || undefined,
        notes: notes.trim(),
      });
      navigate(`/patients/${existing.id}`);
    } else {
      addPatient({
        id: normalizedId,
        ageBand,
        sex,
        cohort: cohort.trim() || undefined,
        notes: notes.trim() || 'Demo pseudonymous cohort record.',
      });
      navigate(`/patients/${normalizedId}`);
    }
  };

  return (
    <AppShell
      breadcrumbs={[
        { label: 'Dashboard', to: '/dashboard' },
        { label: 'Patient Records', to: '/patients' },
        { label: isEdit ? `Edit ${existing?.id}` : 'New Patient Record' },
      ]}
    >
      <div className="max-w-2xl w-full flex flex-col gap-md">
        <div>
          <h1 className="font-headline text-headline-lg text-on-surface">
            {isEdit ? `Edit Patient ${existing?.id}` : 'Create Pseudonymous Patient Record'}
          </h1>
          <p className="font-body text-body-md text-on-surface-variant">
            Store de-identified research metadata only. Do not enter real patient names, MRNs, or direct PHI.
          </p>
        </div>

        <form
          onSubmit={handleSubmit}
          className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md"
        >
          {formError && (
            <div
              role="alert"
              className="flex items-start gap-sm p-sm rounded-sm bg-error-container text-on-error-container font-body text-body-sm"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{formError}</span>
            </div>
          )}

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">
              Pseudonymous Patient ID <span className="text-error">*</span>
            </span>
            <input
              type="text"
              value={idValue}
              onChange={(e) => setIdValue(e.target.value)}
              disabled={isEdit}
              required
              placeholder="PT-0501"
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface font-mono text-mono-sm text-on-surface disabled:bg-surface-muted disabled:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none"
            />
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-md">
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Age Band</span>
              <select
                value={ageBand}
                onChange={(e) => setAgeBand(e.target.value)}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              >
                {AGE_BANDS.map((band) => (
                  <option key={band} value={band}>
                    {band}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Sex</span>
              <select
                value={sex}
                onChange={(e) => setSex(e.target.value as MockPatientRecord['sex'])}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              >
                <option value="Unspecified">Unspecified</option>
                <option value="F">Female (F)</option>
                <option value="M">Male (M)</option>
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
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">Research Notes</span>
            <textarea
              rows={4}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Non-identifying study notes (e.g., baseline PA chest radiograph series)…"
              className="p-sm rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none"
            />
          </label>

          <div className="flex flex-wrap justify-end gap-sm pt-sm border-t border-outline">
            <Link
              to={isEdit && existing ? `/patients/${existing.id}` : '/patients'}
              className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg inline-flex items-center"
            >
              Cancel
            </Link>
            <button
              type="submit"
              className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              <Save className="w-4 h-4" aria-hidden="true" />
              {isEdit ? 'Save Changes' : 'Create Patient Record'}
            </button>
          </div>
        </form>
      </div>
    </AppShell>
  );
}
