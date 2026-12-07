import { AlertCircle, CheckCircle2, Eye, EyeOff, Link2Off } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';
import { useAuth } from '../../context/AuthContext';

export function PasswordRecoveryPage() {
  const location = useLocation();
  const {
    configured,
    passwordRecoveryPending,
    sendPasswordReset,
    updatePassword,
  } = useAuth();

  const hasExpiredCallbackError = useMemo(() => {
    const raw = `${location.search}${location.hash}`.toLowerCase();
    return raw.includes('error_code=otp_expired') || raw.includes('error=access_denied');
  }, [location.hash, location.search]);

  const [email, setEmail] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showNew, setShowNew] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sentNotice, setSentNotice] = useState(false);
  const [resetDone, setResetDone] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const handleForgotSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.includes('@')) {
      setErrorMsg('Enter a valid email address.');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    const res = await sendPasswordReset(email.trim());
    setSubmitting(false);
    if (res.error) {
      setErrorMsg(res.error);
      return;
    }
    setSentNotice(true);
  };

  const handleResetSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newPassword.length < 8 || !/[A-Z]/.test(newPassword) || !/[0-9]/.test(newPassword)) {
      setErrorMsg('Password must be at least 8 characters with uppercase and numeric characters.');
      return;
    }
    if (newPassword !== confirmPassword) {
      setErrorMsg('Passwords do not match.');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    const res = await updatePassword(newPassword);
    setSubmitting(false);
    if (res.error) {
      setErrorMsg(res.error);
      return;
    }
    setResetDone(true);
  };

  const activeView = resetDone
    ? 'success'
    : hasExpiredCallbackError
      ? 'expired'
      : passwordRecoveryPending
        ? 'reset'
        : 'forgot';

  return (
    <AuthShell footerText="Supabase Auth · RadiLens Research Platform">
      {activeView === 'forgot' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-lg">
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">
              Reset your password
            </h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Enter your registered email to request a Supabase password recovery link.
            </p>
          </div>

          {sentNotice ? (
            <div
              className="p-sm rounded-sm bg-success-container text-on-success-container font-body text-body-sm"
              role="status"
            >
              Recovery request submitted. If an account exists for{' '}
              <span className="font-mono text-mono-sm">{email}</span>, a recovery email will arrive shortly. Open that link to set a new password.
            </div>
          ) : (
            <form onSubmit={handleForgotSubmit} className="flex flex-col gap-md" noValidate>
              <label className="flex flex-col gap-micro">
                <span className="font-label text-label-md text-on-surface">Email address</span>
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                  placeholder="researcher@university.edu"
                  className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
                />
              </label>
              {errorMsg && (
                <p className="flex items-center gap-xs font-body text-body-sm text-error" role="alert">
                  <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                  {errorMsg}
                </p>
              )}
              <button
                type="submit"
                disabled={submitting || !configured}
                className="w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover disabled:opacity-55 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
              >
                {submitting ? 'Requesting Link…' : 'Send Reset Link'}
              </button>
            </form>
          )}

          <div className="pt-sm border-t border-outline text-center">
            <Link to="/auth/sign-in" className="font-label text-label-lg text-primary hover:underline">
              Back to Sign In
            </Link>
          </div>
        </section>
      )}

      {activeView === 'reset' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-lg">
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">Set a new password</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Choose a strong password of at least 8 characters with uppercase and numeric characters.
            </p>
          </div>
          <form onSubmit={handleResetSubmit} className="flex flex-col gap-md" noValidate>
            <div className="flex flex-col gap-micro">
              <label htmlFor="reset-pw" className="font-label text-label-md text-on-surface">New password</label>
              <div className="relative flex items-center">
                <input
                  id="reset-pw"
                  type={showNew ? 'text' : 'password'}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  required
                  placeholder="Enter new password"
                  className="w-full min-h-[40px] pl-sm pr-xl py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
                />
                <button
                  type="button"
                  aria-label={showNew ? 'Hide password' : 'Show password'}
                  onClick={() => setShowNew((s) => !s)}
                  className="absolute right-xs p-micro text-text-muted hover:text-on-surface rounded-xs"
                >
                  {showNew ? <EyeOff className="w-[18px] h-[18px]" /> : <Eye className="w-[18px] h-[18px]" />}
                </button>
              </div>
            </div>
            <label className="flex flex-col gap-micro">
              <span className="font-label text-label-md text-on-surface">Confirm new password</span>
              <input
                type={showNew ? 'text' : 'password'}
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                required
                placeholder="Re-enter new password"
                className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
              />
            </label>
            {errorMsg && (
              <p className="font-body text-body-sm text-error" role="alert">
                {errorMsg}
              </p>
            )}
            <button
              type="submit"
              disabled={submitting}
              className="w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover disabled:opacity-55"
            >
              {submitting ? 'Updating Password…' : 'Update Password'}
            </button>
          </form>
        </section>
      )}

      {activeView === 'expired' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-error-container text-on-error-container flex items-center justify-center">
            <Link2Off className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">
              Reset link expired or invalid
            </h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              This password recovery link has expired or has already been used. Request a new link from sign-in.
            </p>
          </div>
          <Link
            to="/auth/password-recovery"
            className="inline-flex items-center justify-center w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            Request New Reset Link
          </Link>
          <Link to="/auth/sign-in" className="text-center font-label text-label-lg text-primary hover:underline">
            Return to Sign In
          </Link>
        </section>
      )}

      {activeView === 'success' && (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-success-container text-on-success-container flex items-center justify-center">
            <CheckCircle2 className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">Password updated</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Your password has been updated. Continue into your RadiLens research workspace.
            </p>
          </div>
          <Link
            to="/dashboard"
            className="inline-flex items-center justify-center w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            Continue to Dashboard
          </Link>
        </section>
      )}
    </AuthShell>
  );
}
