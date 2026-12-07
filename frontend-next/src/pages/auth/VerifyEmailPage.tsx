import { AlertCircle, BadgeCheck, MailWarning } from 'lucide-react';
import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';
import { useAuth } from '../../context/AuthContext';

export function VerifyEmailPage() {
  const location = useLocation();
  const { configured, session, user, resendVerification } = useAuth();
  const stateEmail = (location.state as { email?: string } | null)?.email;

  const [emailInput, setEmailInput] = useState(stateEmail || user?.email || '');
  const [sending, setSending] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const isConfirmed = Boolean(session && user?.email_confirmed_at);

  const handleResend = async () => {
    const target = emailInput.trim();
    if (!target || !target.includes('@')) {
      setErrorMessage('Enter the registered email address to resend verification.');
      return;
    }
    setSending(true);
    setErrorMessage(null);
    setStatusMessage(null);
    const res = await resendVerification(target);
    setSending(false);
    if (res.error) {
      setErrorMessage(res.error);
    } else {
      setStatusMessage(
        'Verification resend request accepted by Supabase. Check your inbox (custom SMTP is required for public production volume).',
      );
    }
  };

  return (
    <AuthShell footerText="RadiLens · Free Research Platform">
      {isConfirmed ? (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-success-container text-on-success-container flex items-center justify-center">
            <BadgeCheck className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">Email verified</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Your email address (<span className="font-mono text-mono-sm text-on-surface">{user?.email}</span>) is verified. Complete your research profile to enter the RadiLens workspace.
            </p>
          </div>
          <Link
            to="/onboarding"
            className="inline-flex items-center justify-center w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            Continue to Account Setup
          </Link>
        </section>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-primary-container text-on-primary-container flex items-center justify-center">
            <MailWarning className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">
              Verify your email address
            </h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Open the confirmation link sent by Supabase to activate your account before signing in.
            </p>
          </div>

          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">Email address</span>
            <input
              type="email"
              value={emailInput}
              onChange={(e) => setEmailInput(e.target.value)}
              placeholder="researcher@university.edu"
              className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
            />
          </label>

          {errorMessage && (
            <div
              className="p-sm rounded-sm bg-error-container text-on-error-container flex items-start gap-xs font-body text-body-sm"
              role="alert"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{errorMessage}</span>
            </div>
          )}

          {statusMessage && (
            <p className="font-body text-body-sm text-on-success-container" role="status">
              {statusMessage}
            </p>
          )}

          <button
            type="button"
            disabled={sending || !configured}
            onClick={handleResend}
            className="w-full min-h-10 px-md py-xs rounded-sm bg-surface-card text-on-surface border border-outline hover:bg-surface-muted disabled:opacity-55 disabled:cursor-not-allowed font-label text-label-lg"
          >
            {sending ? 'Sending…' : 'Resend Verification Email'}
          </button>

          <div className="pt-sm border-t border-outline text-center">
            <Link to="/auth/sign-in" className="font-label text-label-lg text-primary hover:underline">
              Return to Sign In
            </Link>
          </div>
        </section>
      )}
    </AuthShell>
  );
}
