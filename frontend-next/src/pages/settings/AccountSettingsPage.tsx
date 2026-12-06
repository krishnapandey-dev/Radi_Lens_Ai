import { AlertTriangle, CheckCircle2, Download, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useStudio } from '../../context/StudioContext';
import { CLASSIFIERS, MOCK_ACTIVITY_LOG, XAI_METHODS } from '../../mocks/mockData';
import type { AnalysisMode, ModelId, XAITechnique } from '../../types/radiology';

type SettingsTab = 'profile' | 'security' | 'preferences' | 'storage' | 'activity';

export function AccountSettingsPage() {
  const { accountSettings, updateAccountSettings, analyses, reports } = useStudio();
  const [activeTab, setActiveTab] = useState<SettingsTab>('profile');
  const [formState, setFormState] = useState(accountSettings);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteText, setDeleteText] = useState('');

  const handleSave = (msg = 'Account preferences saved and synced to Studio defaults.') => {
    updateAccountSettings(formState);
    setToastMsg(msg);
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Account Settings' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <div className="flex flex-wrap items-center gap-sm">
            <h1 className="font-headline text-headline-lg text-on-surface">Account Settings</h1>
            <StatusBadge tone="primary" label="Individual Research Account" />
          </div>
          <p className="font-body text-body-md text-on-surface-variant">
            Manage individual researcher profile, default Studio parameters, and session preferences.
          </p>
        </div>
      </div>

      {toastMsg && (
        <div
          role="status"
          className="flex items-center justify-between gap-md p-md rounded-md bg-success-container text-on-success-container border border-success/30 font-body text-body-sm"
        >
          <span className="inline-flex items-center gap-xs">
            <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
            {toastMsg}
          </span>
          <button
            type="button"
            onClick={() => setToastMsg(null)}
            className="font-label text-label-md underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Tab Bar */}
      <div role="tablist" aria-label="Account settings sections" className="flex flex-wrap gap-xs">
        {(
          [
            { id: 'profile', label: 'Profile' },
            { id: 'security', label: 'Security' },
            { id: 'preferences', label: 'Preferences' },
            { id: 'storage', label: 'Data & Storage' },
            { id: 'activity', label: 'Activity History' },
          ] as const
        ).map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={`min-h-10 px-md py-xs rounded-sm font-label text-label-lg ${
                active
                  ? 'bg-primary-container text-on-primary-container'
                  : 'bg-surface-card border border-outline text-on-surface-variant hover:bg-surface-muted'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Profile Panel */}
      {activeTab === 'profile' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Researcher Profile</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-md">
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Display Name</span>
              <input
                type="text"
                value={formState.displayName}
                onChange={(e) => setFormState({ ...formState, displayName: e.target.value })}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              />
            </label>
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Research Email</span>
              <input
                type="email"
                value={formState.email}
                onChange={(e) => setFormState({ ...formState, email: e.target.value })}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              />
            </label>
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Institution / Lab</span>
              <input
                type="text"
                value={formState.institution}
                onChange={(e) => setFormState({ ...formState, institution: e.target.value })}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              />
            </label>
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Research Role</span>
              <input
                type="text"
                value={formState.researchRole}
                onChange={(e) => setFormState({ ...formState, researchRole: e.target.value })}
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              />
            </label>
          </div>
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => handleSave('Profile details updated for current demo session.')}
              className="min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              Save Profile
            </button>
          </div>
        </section>
      )}

      {/* Security Panel */}
      {activeTab === 'security' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">Session & Security</h2>
          <p className="font-body text-body-sm text-on-surface-variant">
            Phase 2.2 runs in local frontend demonstration mode without external authentication backends.
          </p>
          <div className="p-md rounded-sm bg-surface border border-outline flex flex-col sm:flex-row sm:items-center justify-between gap-sm">
            <div>
              <p className="font-title text-title-md text-on-surface">Demo Authentication State</p>
              <p className="font-body text-body-sm text-on-surface-variant">
                Signed in as {formState.email} (Individual Researcher Scope)
              </p>
            </div>
            <Link
              to="/auth/sign-in"
              className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg inline-flex items-center self-start sm:self-center"
            >
              Switch / Sign Out
            </Link>
          </div>
        </section>
      )}

      {/* Preferences Panel */}
      {activeTab === 'preferences' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-md">
          <h2 className="font-title text-title-lg text-on-surface">
            Default AI Diagnostic Studio Preferences
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-md">
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Default Analysis Mode</span>
              <select
                value={formState.defaultMode}
                onChange={(e) =>
                  setFormState({ ...formState, defaultMode: e.target.value as AnalysisMode })
                }
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              >
                <option value="quick">Quick</option>
                <option value="detailed">Detailed</option>
                <option value="comparative">Comparative</option>
              </select>
            </label>

            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Preferred Primary Model</span>
              <select
                value={formState.preferredModel}
                onChange={(e) =>
                  setFormState({ ...formState, preferredModel: e.target.value as ModelId })
                }
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              >
                {CLASSIFIERS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Default XAI Technique</span>
              <select
                value={formState.defaultXai}
                onChange={(e) =>
                  setFormState({ ...formState, defaultXai: e.target.value as XAITechnique })
                }
                className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface text-on-surface font-body text-body-sm"
              >
                {XAI_METHODS.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-col gap-xs pt-xs border-t border-outline">
            <span className="font-label text-label-md text-on-surface">Notification Triggers</span>
            <label className="inline-flex items-center gap-xs font-body text-body-sm text-on-surface">
              <input
                type="checkbox"
                checked={formState.notifyAnalysisComplete}
                onChange={(e) =>
                  setFormState({ ...formState, notifyAnalysisComplete: e.target.checked })
                }
                className="w-4 h-4 accent-primary"
              />
              Notify when simulated analysis finishes
            </label>
            <label className="inline-flex items-center gap-xs font-body text-body-sm text-on-surface">
              <input
                type="checkbox"
                checked={formState.notifyDisagreement}
                onChange={(e) =>
                  setFormState({ ...formState, notifyDisagreement: e.target.checked })
                }
                className="w-4 h-4 accent-primary"
              />
              Highlight multi-model disagreement alerts
            </label>
            <label className="inline-flex items-center gap-xs font-body text-body-sm text-on-surface">
              <input
                type="checkbox"
                checked={formState.notifyReportReady}
                onChange={(e) =>
                  setFormState({ ...formState, notifyReportReady: e.target.checked })
                }
                className="w-4 h-4 accent-primary"
              />
              Notify when A4 research report preview is ready
            </label>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => handleSave('Studio defaults updated and synced.')}
              className="min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg"
            >
              Save Preferences
            </button>
          </div>
        </section>
      )}

      {/* Data & Storage Panel */}
      {activeTab === 'storage' && (
        <section className="flex flex-col gap-md">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-md">
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <span className="font-label text-label-md text-text-muted block">Session Analyses</span>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">
                {Object.keys(analyses).length}
              </span>
            </article>
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <span className="font-label text-label-md text-text-muted block">Generated Reports</span>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">
                {reports.length}
              </span>
            </article>
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <span className="font-label text-label-md text-text-muted block">Image Persistence</span>
              <span className="font-headline text-headline-md text-on-surface">In-Memory Only</span>
            </article>
            <article className="bg-surface-card border border-outline rounded-md p-md shadow-sm">
              <span className="font-label text-label-md text-text-muted block">Demo Quota</span>
              <span className="font-headline text-headline-md text-on-surface tabular-nums">20.4%</span>
            </article>
          </div>

          <article className="bg-surface-card border border-outline rounded-md p-lg shadow-sm flex flex-col gap-sm">
            <p className="font-body text-body-sm text-on-surface-variant">
              Patient radiograph uploads are held strictly in browser memory for the active session and are never persisted to localStorage.
            </p>
            <div className="flex flex-wrap gap-sm">
              <button
                type="button"
                onClick={() =>
                  setToastMsg('Research archive bundle preparation simulated (demo mode).')
                }
                className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                <Download className="w-4 h-4" aria-hidden="true" />
                Export Research Archive
              </button>
              <Link
                to="/history"
                className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                Manage Analysis Records
              </Link>
            </div>
          </article>

          <article className="bg-surface-card border border-error/40 rounded-md p-lg shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-md">
            <div>
              <h2 className="font-title text-title-lg text-error">Delete Research Account</h2>
              <p className="font-body text-body-sm text-on-surface-variant">
                Demonstrates permanent account deletion confirmation flow (no remote account exists in demo mode).
              </p>
            </div>
            <button
              type="button"
              onClick={() => setDeleteOpen(true)}
              className="inline-flex items-center gap-xs min-h-10 px-md py-xs rounded-sm bg-error text-on-error hover:bg-error/90 font-label text-label-lg shrink-0 self-start sm:self-center"
            >
              <Trash2 className="w-4 h-4" aria-hidden="true" />
              Delete Account
            </button>
          </article>
        </section>
      )}

      {/* Activity History Panel */}
      {activeTab === 'activity' && (
        <section className="bg-surface-card border border-outline rounded-md shadow-sm overflow-hidden">
          <div className="p-lg border-b border-outline">
            <h2 className="font-title text-title-lg text-on-surface">Recent Account Activity</h2>
            <p className="font-body text-body-sm text-on-surface-variant">
              Illustrative audit log of authentication, configuration changes, and report exports.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-outline bg-surface">
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Timestamp (UTC)</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Event</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Context</th>
                  <th className="px-lg py-sm font-label text-label-md text-on-surface-variant">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline font-body text-body-sm">
                {MOCK_ACTIVITY_LOG.map((entry) => (
                  <tr key={entry.id}>
                    <td className="px-lg py-sm font-mono text-mono-sm text-on-surface-variant tabular-nums">
                      {entry.timestampUtc}
                    </td>
                    <td className="px-lg py-sm text-on-surface font-medium">{entry.event}</td>
                    <td className="px-lg py-sm text-on-surface-variant">{entry.context}</td>
                    <td className="px-lg py-sm">
                      <StatusBadge
                        tone={
                          entry.status === 'Verified'
                            ? 'success'
                            : entry.status === 'Completed'
                              ? 'primary'
                              : 'neutral'
                        }
                        label={entry.status}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Delete Confirmation Modal */}
      {deleteOpen && (
        <div className="fixed inset-0 z-50 bg-on-surface/50 flex items-center justify-center p-md">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-acc-title"
            className="bg-surface-card border border-outline rounded-md max-w-md w-full p-lg shadow-lg flex flex-col gap-md"
          >
            <div className="flex items-start gap-sm">
              <AlertTriangle className="w-6 h-6 text-error shrink-0" aria-hidden="true" />
              <div>
                <h2 id="delete-acc-title" className="font-title text-title-lg text-on-surface">
                  Confirm Account Deletion
                </h2>
                <p className="font-body text-body-sm text-on-surface-variant mt-micro">
                  Type <span className="font-mono text-mono-sm text-on-surface">DELETE</span> to simulate permanent account removal.
                </p>
              </div>
            </div>
            <input
              type="text"
              value={deleteText}
              onChange={(e) => setDeleteText(e.target.value)}
              placeholder="Type DELETE"
              aria-label="Type DELETE to confirm"
              className="min-h-10 px-sm py-xs rounded-sm border border-outline bg-surface font-mono text-mono-sm text-on-surface"
            />
            <div className="flex justify-end gap-sm">
              <button
                type="button"
                onClick={() => {
                  setDeleteOpen(false);
                  setDeleteText('');
                }}
                className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleteText.trim() !== 'DELETE'}
                onClick={() => {
                  setDeleteOpen(false);
                  setDeleteText('');
                  setToastMsg('Demo account deletion simulated; local session remains active.');
                }}
                className="min-h-10 px-md py-xs rounded-sm bg-error text-on-error hover:bg-error/90 disabled:bg-surface-muted disabled:text-on-surface-variant disabled:cursor-not-allowed font-label text-label-lg"
              >
                Permanently Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </AppShell>
  );
}
