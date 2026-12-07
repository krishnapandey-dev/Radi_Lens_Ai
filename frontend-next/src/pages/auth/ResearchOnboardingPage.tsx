import { AlertCircle } from 'lucide-react';
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';
import { useAuth } from '../../context/AuthContext';

export function ResearchOnboardingPage() {
  const navigate = useNavigate();
  const { profile, completeOnboarding } = useAuth();
  const [displayName, setDisplayName] = useState(profile?.display_name ?? '');
  const [institution, setInstitution] = useState(profile?.institution ?? '');
  const [role, setRole] = useState(profile?.research_role ?? '');
  const [researchAck, setResearchAck] = useState(false);
  const [privacyAck, setPrivacyAck] = useState(false);
  const [nameError, setNameError] = useState<string | null>(null);
  const [ackError, setAckError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    let ok = true;
    if (!displayName.trim()) {
      setNameError('Display name is required.');
      ok = false;
    } else {
      setNameError(null);
    }
    if (!researchAck || !privacyAck) {
      setAckError('Both acknowledgments are required to continue.');
      ok = false;
    } else {
      setAckError(null);
    }
    if (!ok) return;

    setSaving(true);
    setSubmitError(null);
    const res = await completeOnboarding({
      displayName: displayName.trim(),
      institution: institution.trim(),
      researchRole: role,
    });
    setSaving(false);

    if (res.error) {
      setSubmitError(res.error);
      return;
    }
    navigate('/dashboard', { replace: true });
  };

  return (
    <AuthShell maxWidthClass="max-w-lg" footerText="Individual researcher account · Research Use Only">
      <div className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-lg">
        <div>
          <span className="font-mono text-mono-sm text-primary">ACCOUNT SETUP</span>
          <h1 className="font-headline text-headline-md text-on-surface mt-micro mb-micro">
            Complete your research profile
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            RadiLens uses individual accounts only. Reviewer permissions are assigned strictly server-side.
          </p>
        </div>

        {submitError && (
          <div
            role="alert"
            className="p-sm rounded-sm bg-error-container text-on-error-container flex items-start gap-xs font-body text-body-sm"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{submitError}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex flex-col gap-md" noValidate>
          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">
              Display name <span className="text-error">*</span>
            </span>
            <input
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              required
              placeholder="Dr. Elena Vance"
              className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
            />
            {nameError && (
              <span className="font-body text-body-sm text-error" role="alert">
                {nameError}
              </span>
            )}
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">
              Institution <span className="text-text-muted">(optional)</span>
            </span>
            <input
              type="text"
              value={institution}
              onChange={(e) => setInstitution(e.target.value)}
              placeholder="Department of Biomedical Imaging"
              className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
            />
          </label>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">
              Research role <span className="text-text-muted">(optional)</span>
            </span>
            <select
              value={role}
              onChange={(e) => setRole(e.target.value)}
              className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
            >
              <option value="">Select a role…</option>
              <option value="researcher">Medical Imaging Researcher</option>
              <option value="student">Graduate / Medical Student</option>
              <option value="clinician_researcher">Clinical Academic Collaborator</option>
              <option value="educator">Educator / Faculty</option>
            </select>
          </label>

          <div className="p-md rounded-sm bg-surface border border-outline space-y-sm">
            <label className="flex items-start gap-xs cursor-pointer">
              <input
                type="checkbox"
                checked={researchAck}
                onChange={(e) => setResearchAck(e.target.checked)}
                required
                className="mt-micro rounded-xs border-outline-strong text-primary focus:ring-primary"
              />
              <span className="font-body text-body-sm text-on-surface">
                I understand RadiLens is a research and educational platform and must not be used for autonomous clinical diagnosis or patient care.
              </span>
            </label>
            <label className="flex items-start gap-xs cursor-pointer">
              <input
                type="checkbox"
                checked={privacyAck}
                onChange={(e) => setPrivacyAck(e.target.checked)}
                required
                className="mt-micro rounded-xs border-outline-strong text-primary focus:ring-primary"
              />
              <span className="font-body text-body-sm text-on-surface">
                I agree to the Privacy Policy and Terms of Use, and will not upload identifiable personal health information.
              </span>
            </label>
            {ackError && (
              <span className="block font-body text-body-sm text-error" role="alert">
                {ackError}
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={saving}
            className="w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover disabled:opacity-55 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            {saving ? 'Saving Profile…' : 'Enter RadiLens Workspace'}
          </button>
        </form>
      </div>
    </AuthShell>
  );
}
