import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, CheckCircle2, Download, Loader2, ShieldAlert } from 'lucide-react';
import { useEffect, useState } from 'react';
import { AppShell } from '../../components/ui/AppShell';
import { StatusBadge } from '../../components/ui/StatusBadge';
import { useAuth } from '../../context/AuthContext';
import {
  ApiError,
  downloadExportZip,
  fetchBackendSettings,
  fetchStorageUsage,
  listBackendActivity,
  updateBackendSettings,
} from '../../services/apiClient';
import type { AnalysisMode, BackendSettingsUpdateRequest, ModelId, XAITechnique } from '../../types/radiology';

type SettingsTab = 'profile' | 'security' | 'preferences' | 'storage' | 'activity';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function AccountSettingsPage() {
  const { user, profile, updatePassword, refreshProfile } = useAuth();
  const queryClient = useQueryClient();

  const [activeTab, setActiveTab] = useState<SettingsTab>('profile');
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [displayName, setDisplayName] = useState('');
  const [institution, setInstitution] = useState('');
  const [researchRole, setResearchRole] = useState('');
  const [defaultMode, setDefaultMode] = useState<AnalysisMode>('comparative');
  const [preferredModel, setPreferredModel] = useState<ModelId>('densenet121');
  const [defaultXai, setDefaultXai] = useState<XAITechnique>('gradcam');
  const [notifyComplete, setNotifyComplete] = useState(true);
  const [notifyDisagree, setNotifyDisagree] = useState(true);
  const [notifyReport, setNotifyReport] = useState(true);

  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [exporting, setExporting] = useState(false);

  const settingsQuery = useQuery({
    queryKey: ['settings', user?.id],
    queryFn: ({ signal }) => fetchBackendSettings(signal),
    enabled: Boolean(user?.id),
  });

  const storageQuery = useQuery({
    queryKey: ['storage-usage', user?.id],
    queryFn: ({ signal }) => fetchStorageUsage(signal),
    enabled: Boolean(user?.id && activeTab === 'storage'),
  });

  const activityQuery = useQuery({
    queryKey: ['activity', user?.id],
    queryFn: ({ signal }) => listBackendActivity({ limit: 30, offset: 0, signal }),
    enabled: Boolean(user?.id && activeTab === 'activity'),
  });

  useEffect(() => {
    if (settingsQuery.data) {
      setDisplayName(settingsQuery.data.display_name);
      setInstitution(settingsQuery.data.institution);
      setResearchRole(settingsQuery.data.research_role);
      setDefaultMode(settingsQuery.data.default_mode);
      setPreferredModel(settingsQuery.data.preferred_model);
      setDefaultXai(settingsQuery.data.default_xai);
      setNotifyComplete(settingsQuery.data.notify_analysis_complete);
      setNotifyDisagree(settingsQuery.data.notify_disagreement);
      setNotifyReport(settingsQuery.data.notify_report_ready);
    }
  }, [settingsQuery.data]);

  const updateMutation = useMutation({
    mutationFn: (patch: BackendSettingsUpdateRequest) => updateBackendSettings(patch),
    onSuccess: async () => {
      setErrorMsg(null);
      setToastMsg('Settings saved to PostgreSQL.');
      await refreshProfile();
      void queryClient.invalidateQueries({ queryKey: ['settings'] });
    },
    onError: (err: unknown) => {
      setToastMsg(null);
      setErrorMsg(err instanceof ApiError ? err.detail : 'Failed to save settings.');
    },
  });

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setToastMsg(null);
    if (newPassword.length < 8) {
      setErrorMsg('Password must be at least 8 characters.');
      return;
    }
    if (newPassword !== confirmPassword) {
      setErrorMsg('Passwords do not match.');
      return;
    }
    const { error } = await updatePassword(newPassword);
    if (error) {
      setErrorMsg(error);
      return;
    }
    setNewPassword('');
    setConfirmPassword('');
    setToastMsg('Password updated via Supabase Auth.');
  };

  const handleExportZip = async () => {
    try {
      setExporting(true);
      setErrorMsg(null);
      const { blob } = await downloadExportZip();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `radilens_export_${new Date().toISOString().slice(0, 10)}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.detail : 'Export download failed.');
    } finally {
      setExporting(false);
    }
  };

  return (
    <AppShell breadcrumbs={[{ label: 'Dashboard', to: '/dashboard' }, { label: 'Account Settings' }]}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-md">
        <div>
          <div className="flex flex-wrap items-center gap-sm">
            <h1 className="font-headline text-headline-lg text-on-surface">Account Settings</h1>
            <StatusBadge
              tone={profile?.is_reviewer ? 'success' : 'primary'}
              label={profile?.is_reviewer ? 'Authorized Reviewer' : 'Researcher Account'}
            />
          </div>
          <p className="font-body text-body-md text-on-surface-variant">
            Manage researcher profile, default Studio parameters, private storage usage, and audit history.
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
          <button type="button" onClick={() => setToastMsg(null)} className="font-label text-label-md">
            Dismiss
          </button>
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="flex items-center gap-xs p-md rounded-md bg-error-container/60 text-on-error-container border border-error/40 font-body text-body-sm"
        >
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Tabs */}
      <div className="flex flex-wrap gap-xs border-b border-outline pb-xs" role="tablist">
        {(
          [
            ['profile', 'Profile'],
            ['preferences', 'Analysis & Notifications'],
            ['security', 'Security'],
            ['storage', 'Storage & Export'],
            ['activity', 'Activity Log'],
          ] as Array<[SettingsTab, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={activeTab === key}
            onClick={() => setActiveTab(key)}
            className={`px-md py-xs rounded-sm font-label text-label-md ${
              activeTab === key
                ? 'bg-primary text-on-primary'
                : 'text-on-surface-variant hover:bg-surface-muted'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {settingsQuery.isLoading ? (
        <div className="bg-surface-card border border-outline rounded-md p-xl flex items-center justify-center gap-sm text-on-surface-variant">
          <Loader2 className="w-5 h-5 animate-spin text-primary" aria-hidden="true" />
          <span>Loading workspace settings...</span>
        </div>
      ) : (
        <>
          {activeTab === 'profile' && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                updateMutation.mutate({
                  display_name: displayName,
                  institution,
                  research_role: researchRole,
                });
              }}
              className="bg-surface-card border border-outline rounded-md p-lg shadow-sm max-w-2xl space-y-md"
            >
              <label className="flex flex-col gap-micro">
                <span className="font-label text-label-md text-on-surface">Email</span>
                <input
                  type="email"
                  disabled
                  value={settingsQuery.data?.email ?? profile?.email ?? ''}
                  className="min-h-10 px-sm rounded-sm border border-outline bg-surface-muted text-body-sm opacity-75"
                />
              </label>
              <label className="flex flex-col gap-micro">
                <span className="font-label text-label-md text-on-surface">Display Name</span>
                <input
                  type="text"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                />
              </label>
              <label className="flex flex-col gap-micro">
                <span className="font-label text-label-md text-on-surface">Institution</span>
                <input
                  type="text"
                  value={institution}
                  onChange={(e) => setInstitution(e.target.value)}
                  className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                />
              </label>
              <label className="flex flex-col gap-micro">
                <span className="font-label text-label-md text-on-surface">Research Role</span>
                <input
                  type="text"
                  value={researchRole}
                  onChange={(e) => setResearchRole(e.target.value)}
                  className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                />
              </label>
              <div className="p-sm rounded-sm bg-surface border border-outline text-body-sm text-text-muted">
                Reviewer Authorization: <strong>{profile?.is_reviewer ? 'Granted (server-controlled)' : 'Standard Researcher (read-only)'}</strong>
              </div>
              <button
                type="submit"
                disabled={updateMutation.isPending}
                className="min-h-10 px-lg rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
              >
                {updateMutation.isPending ? 'Saving...' : 'Save Profile'}
              </button>
            </form>
          )}

          {activeTab === 'preferences' && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                updateMutation.mutate({
                  default_mode: defaultMode,
                  preferred_model: preferredModel,
                  default_xai: defaultXai,
                  notify_analysis_complete: notifyComplete,
                  notify_disagreement: notifyDisagree,
                  notify_report_ready: notifyReport,
                });
              }}
              className="bg-surface-card border border-outline rounded-md p-lg shadow-sm max-w-2xl space-y-md"
            >
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-md">
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Default Mode</span>
                  <select
                    value={defaultMode}
                    onChange={(e) => {
                      const next = e.target.value as AnalysisMode;
                      setDefaultMode(next);
                      if (next === 'quick') setDefaultXai('gradcam');
                    }}
                    className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                  >
                    <option value="quick">Quick</option>
                    <option value="detailed">Detailed</option>
                    <option value="comparative">Comparative</option>
                  </select>
                </label>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Preferred Model</span>
                  <select
                    value={preferredModel}
                    onChange={(e) => setPreferredModel(e.target.value as ModelId)}
                    className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                  >
                    <option value="resnet18">resnet18</option>
                    <option value="densenet121">densenet121</option>
                    <option value="vgg16">vgg16</option>
                    <option value="davit_tiny">davit_tiny</option>
                  </select>
                </label>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Default XAI</span>
                  <select
                    value={defaultXai}
                    onChange={(e) => setDefaultXai(e.target.value as XAITechnique)}
                    className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                  >
                    <option value="gradcam">gradcam</option>
                    <option value="gradcam_plus" disabled={defaultMode === 'quick'}>gradcam_plus</option>
                    <option value="lime" disabled={defaultMode === 'quick'}>lime</option>
                    <option value="shap" disabled={defaultMode === 'quick'}>shap</option>
                  </select>
                </label>
              </div>

              <div className="space-y-xs pt-sm border-t border-outline">
                <label className="flex items-center gap-xs text-body-sm">
                  <input type="checkbox" checked={notifyComplete} onChange={(e) => setNotifyComplete(e.target.checked)} />
                  <span>Notify when analyses complete or fail</span>
                </label>
                <label className="flex items-center gap-xs text-body-sm">
                  <input type="checkbox" checked={notifyDisagree} onChange={(e) => setNotifyDisagree(e.target.checked)} />
                  <span>Notify on comparative model disagreement</span>
                </label>
                <label className="flex items-center gap-xs text-body-sm">
                  <input type="checkbox" checked={notifyReport} onChange={(e) => setNotifyReport(e.target.checked)} />
                  <span>Notify when A4 PDF reports are ready</span>
                </label>
              </div>

              <button
                type="submit"
                disabled={updateMutation.isPending}
                className="min-h-10 px-lg rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
              >
                {updateMutation.isPending ? 'Saving...' : 'Save Preferences'}
              </button>
            </form>
          )}

          {activeTab === 'security' && (
            <div className="space-y-md max-w-2xl">
              <form
                onSubmit={(e) => void handlePasswordChange(e)}
                className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-md"
              >
                <h2 className="font-title text-title-lg text-on-surface">Update Password (Supabase Auth)</h2>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">New Password</span>
                  <input
                    type="password"
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                  />
                </label>
                <label className="flex flex-col gap-micro">
                  <span className="font-label text-label-md text-on-surface">Confirm New Password</span>
                  <input
                    type="password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    className="min-h-10 px-sm rounded-sm border border-outline bg-surface text-body-sm"
                  />
                </label>
                <button
                  type="submit"
                  className="min-h-10 px-lg rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
                >
                  Update Password
                </button>
              </form>

              <div className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-xs">
                <div className="flex items-center gap-xs text-on-surface font-title text-title-md">
                  <ShieldAlert className="w-5 h-5 text-warning" aria-hidden="true" />
                  <span>Account Deletion Unavailable</span>
                </div>
                <p className="font-body text-body-sm text-text-muted">
                  Self-service profile deletion is disabled by database policy to protect audit history and trusted review records. Contact a system administrator if workspace offboarding is required.
                </p>
              </div>
            </div>
          )}

          {activeTab === 'storage' && (
            <div className="bg-surface-card border border-outline rounded-md p-lg shadow-sm max-w-2xl space-y-md">
              <div className="flex items-center justify-between">
                <h2 className="font-title text-title-lg text-on-surface">Private Object Storage Usage</h2>
                <button
                  type="button"
                  disabled={exporting}
                  onClick={() => void handleExportZip()}
                  className="inline-flex items-center gap-xs min-h-10 px-md rounded-sm bg-primary text-on-primary font-label text-label-md hover:bg-primary-hover disabled:opacity-50"
                >
                  <Download className="w-4 h-4" aria-hidden="true" />
                  {exporting ? 'Exporting ZIP...' : 'Export Research ZIP'}
                </button>
              </div>

              {storageQuery.isLoading ? (
                <p className="text-body-sm text-text-muted">Loading storage metrics...</p>
              ) : storageQuery.data ? (
                <>
                  <dl className="grid grid-cols-2 sm:grid-cols-4 gap-sm text-body-sm">
                    <div className="p-sm rounded-sm bg-surface border border-outline">
                      <dt className="text-text-muted">Uploads</dt>
                      <dd className="font-medium tabular-nums">
                        {storageQuery.data.upload_files} ({formatBytes(storageQuery.data.upload_bytes)})
                      </dd>
                    </div>
                    <div className="p-sm rounded-sm bg-surface border border-outline">
                      <dt className="text-text-muted">Artifacts</dt>
                      <dd className="font-medium tabular-nums">
                        {storageQuery.data.artifact_files} ({formatBytes(storageQuery.data.artifact_bytes)})
                      </dd>
                    </div>
                    <div className="p-sm rounded-sm bg-surface border border-outline">
                      <dt className="text-text-muted">PDF Reports</dt>
                      <dd className="font-medium tabular-nums">
                        {storageQuery.data.report_files} ({formatBytes(storageQuery.data.report_bytes)})
                      </dd>
                    </div>
                    <div className="p-sm rounded-sm bg-surface border border-outline">
                      <dt className="text-text-muted">Your Quota</dt>
                      <dd className="font-medium tabular-nums">
                        {formatBytes(storageQuery.data.total_bytes)} / {formatBytes(storageQuery.data.per_user_budget_bytes)}
                      </dd>
                    </div>
                  </dl>
                  <p className="text-xs text-text-muted">
                    Provider: {storageQuery.data.storage_provider.toUpperCase()} · Persistence: {storageQuery.data.persistence_mode} · {storageQuery.data.persistence_warning}
                  </p>
                </>
              ) : (
                <p className="text-body-sm text-error">Failed to load storage usage.</p>
              )}
            </div>
          )}

          {activeTab === 'activity' && (
            <div className="bg-surface-card border border-outline rounded-md p-lg shadow-sm space-y-sm">
              <h2 className="font-title text-title-lg text-on-surface">Workspace Activity Log</h2>
              {activityQuery.isLoading ? (
                <p className="text-body-sm text-text-muted">Loading activity...</p>
              ) : (activityQuery.data?.items ?? []).length === 0 ? (
                <p className="text-body-sm text-text-muted">No recorded activity events yet.</p>
              ) : (
                <div className="divide-y divide-outline text-body-sm">
                  {(activityQuery.data?.items ?? []).map((ev) => (
                    <div key={ev.event_id} className="py-sm flex items-center justify-between gap-sm">
                      <div>
                        <span className="font-medium text-on-surface">{ev.event}</span>
                        <span className="block text-xs text-text-muted">
                          {ev.context} · {ev.timestamp_utc.slice(0, 16).replace('T', ' ')} UTC
                        </span>
                      </div>
                      <StatusBadge
                        tone={ev.status === 'Failed' ? 'error' : 'success'}
                        label={ev.status}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </AppShell>
  );
}
