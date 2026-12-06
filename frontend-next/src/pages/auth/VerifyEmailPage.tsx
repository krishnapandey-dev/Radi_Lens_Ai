import { BadgeCheck, MailWarning } from 'lucide-react';
import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';

export function VerifyEmailPage() {
  const location = useLocation();
  const stateEmail = (location.state as { email?: string } | null)?.email;
  const displayEmail = stateEmail || 'researcher@university.edu';

  const [tab, setTab] = useState<'pending' | 'verified'>('pending');
  const [resent, setResent] = useState(false);

  return (
    <AuthShell footerText="RadiLens · Free Research Platform">
      <div className="bg-surface-card border border-outline rounded-sm p-micro flex gap-micro" role="tablist" aria-label="Verification state">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'pending'}
          onClick={() => setTab('pending')}
          className={`flex-1 px-xs py-micro rounded-xs font-label text-label-md ${
            tab === 'pending' ? 'bg-primary text-on-primary' : 'text-on-surface-variant hover:bg-surface-muted'
          }`}
        >
          Awaiting Verification
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'verified'}
          onClick={() => setTab('verified')}
          className={`flex-1 px-xs py-micro rounded-xs font-label text-label-md ${
            tab === 'verified' ? 'bg-primary text-on-primary' : 'text-on-surface-variant hover:bg-surface-muted'
          }`}
        >
          Email Verified
        </button>
      </div>

      {tab === 'pending' ? (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-primary-container text-on-primary-container flex items-center justify-center">
            <MailWarning className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">Verify your email address</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              We sent a verification link to <span className="font-mono text-mono-sm text-on-surface">{displayEmail}</span>. Open the link in your inbox to activate your account.
            </p>
          </div>
          <div className="flex flex-col gap-xs pt-xs">
            <button
              type="button"
              onClick={() => setResent(true)}
              className="w-full min-h-10 px-md py-xs rounded-sm bg-surface-card text-on-surface border border-outline hover:bg-surface-muted font-label text-label-lg"
            >
              Resend Verification Email
            </button>
            {resent && (
              <p className="font-body text-body-sm text-on-success-container text-center">
                Verification email re-sent (prototype notice).
              </p>
            )}
          </div>
          <div className="pt-sm border-t border-outline text-center">
            <Link to="/auth/sign-in" className="font-label text-label-lg text-primary hover:underline">
              Return to Sign In
            </Link>
          </div>
        </section>
      ) : (
        <section className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-md">
          <div className="w-10 h-10 rounded-full bg-success-container text-on-success-container flex items-center justify-center">
            <BadgeCheck className="w-5 h-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-headline text-headline-md text-on-surface mb-micro">Email verified</h1>
            <p className="font-body text-body-sm text-on-surface-variant">
              Your email address has been confirmed. Complete your brief research profile to enter the RadiLens workspace.
            </p>
          </div>
          <Link
            to="/onboarding"
            className="inline-flex items-center justify-center w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover"
          >
            Continue to Account Setup
          </Link>
        </section>
      )}
    </AuthShell>
  );
}
