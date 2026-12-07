import { AlertCircle, CheckCircle2, Circle, Eye, EyeOff } from 'lucide-react';
import { useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';
import { useAuth } from '../../context/AuthContext';

export function CreateAccountPage() {
  const navigate = useNavigate();
  const { configured, googleOAuthEnabled, session, signUpWithEmail, signInWithGoogle } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [emailError, setEmailError] = useState<string | null>(null);
  const [confirmError, setConfirmError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  if (session) {
    return <Navigate to="/dashboard" replace />;
  }

  const hasMinLength = password.length >= 8;
  const hasUpperAndNumber = /[A-Z]/.test(password) && /[0-9]/.test(password);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    let ok = true;
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      setEmailError('Enter a valid email address.');
      ok = false;
    } else {
      setEmailError(null);
    }

    if (!hasMinLength || !hasUpperAndNumber || password !== confirmPassword) {
      setConfirmError(
        password !== confirmPassword
          ? 'Passwords do not match.'
          : 'Password must satisfy the length and character requirements.',
      );
      ok = false;
    } else {
      setConfirmError(null);
    }

    if (!ok) return;

    setSubmitting(true);
    setSubmitError(null);
    const res = await signUpWithEmail(email.trim(), password);
    setSubmitting(false);

    if (res.error) {
      setSubmitError(res.error);
      return;
    }

    if (res.requiresEmailConfirmation) {
      navigate('/auth/verify-email', { state: { email: email.trim() } });
    } else {
      navigate('/onboarding');
    }
  };

  return (
    <AuthShell footerText="Individual accounts only · No team or billing setup required">
      <div className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-lg">
        <div>
          <h1 className="font-headline text-headline-md text-on-surface mb-micro">
            Create your research account
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Free individual accounts for chest X-ray explainability research.
          </p>
        </div>

        {!configured && (
          <div
            className="p-sm rounded-sm bg-warning-container text-on-warning-container border border-warning/30 font-body text-body-sm"
            role="status"
          >
            Supabase Auth is not configured in this environment. Set <code className="font-mono text-mono-sm">VITE_SUPABASE_URL</code> and <code className="font-mono text-mono-sm">VITE_SUPABASE_PUBLISHABLE_KEY</code> to register.
          </div>
        )}

        {submitError && (
          <div
            className="p-sm rounded-sm bg-error-container text-on-error-container border border-error/30 flex items-start gap-xs font-body text-body-sm"
            role="alert"
          >
            <AlertCircle className="w-[18px] h-[18px] mt-micro shrink-0" aria-hidden="true" />
            <span>{submitError}</span>
          </div>
        )}

        <button
          type="button"
          disabled={!googleOAuthEnabled || submitting}
          onClick={async () => {
            const res = await signInWithGoogle();
            if (res.error) setSubmitError(res.error);
          }}
          className="w-full min-h-10 px-md py-xs rounded-sm bg-surface-card text-on-surface border border-outline hover:bg-surface-muted disabled:opacity-55 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary flex items-center justify-center gap-sm font-label text-label-lg transition-colors duration-state-change"
        >
          <span>
            {googleOAuthEnabled
              ? 'Continue with Google'
              : 'Continue with Google (Unavailable)'}
          </span>
        </button>

        <div className="relative flex items-center">
          <div className="flex-grow border-t border-outline" />
          <span className="px-sm font-label text-label-md text-text-muted">or register with email</span>
          <div className="flex-grow border-t border-outline" />
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col gap-md" noValidate>
          <label className="flex flex-col gap-micro">
            <span className="font-label text-label-md text-on-surface">Email address</span>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              autoComplete="email"
              required
              placeholder="researcher@university.edu"
              className="w-full min-h-[40px] px-sm py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
            />
            {emailError && (
              <span className="font-body text-body-sm text-error" role="alert">
                {emailError}
              </span>
            )}
          </label>

          <div className="flex flex-col gap-micro">
            <label htmlFor="signup-password" className="font-label text-label-md text-on-surface">
              Password
            </label>
            <div className="relative flex items-center">
              <input
                id="signup-password"
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete="new-password"
                required
                placeholder="Create a strong password"
                className="w-full min-h-[40px] pl-sm pr-xl py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
              />
              <button
                type="button"
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                onClick={() => setShowPassword((s) => !s)}
                className="absolute right-xs p-micro text-text-muted hover:text-on-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-xs"
              >
                {showPassword ? <EyeOff className="w-[18px] h-[18px]" /> : <Eye className="w-[18px] h-[18px]" />}
              </button>
            </div>
            <ul className="mt-micro space-y-micro font-body text-body-sm">
              <li className={`flex items-center gap-micro ${hasMinLength ? 'text-on-success-container' : 'text-text-muted'}`}>
                {hasMinLength ? <CheckCircle2 className="w-4 h-4" /> : <Circle className="w-4 h-4" />}
                At least 8 characters
              </li>
              <li className={`flex items-center gap-micro ${hasUpperAndNumber ? 'text-on-success-container' : 'text-text-muted'}`}>
                {hasUpperAndNumber ? <CheckCircle2 className="w-4 h-4" /> : <Circle className="w-4 h-4" />}
                One uppercase letter and one number
              </li>
            </ul>
          </div>

          <div className="flex flex-col gap-micro">
            <label htmlFor="signup-confirm" className="font-label text-label-md text-on-surface">
              Confirm password
            </label>
            <div className="relative flex items-center">
              <input
                id="signup-confirm"
                type={showConfirm ? 'text' : 'password'}
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                autoComplete="new-password"
                required
                placeholder="Re-enter password"
                className="w-full min-h-[40px] pl-sm pr-xl py-xs rounded-sm bg-surface-card text-on-surface border border-outline placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-primary/20 focus:outline-none text-body-md"
              />
              <button
                type="button"
                aria-label={showConfirm ? 'Hide confirm password' : 'Show confirm password'}
                onClick={() => setShowConfirm((s) => !s)}
                className="absolute right-xs p-micro text-text-muted hover:text-on-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-xs"
              >
                {showConfirm ? <EyeOff className="w-[18px] h-[18px]" /> : <Eye className="w-[18px] h-[18px]" />}
              </button>
            </div>
            {confirmError && (
              <span className="font-body text-body-sm text-error" role="alert">
                {confirmError}
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={submitting || !configured}
            className="w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover disabled:opacity-55 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 transition-colors duration-state-change"
          >
            {submitting ? 'Creating Account…' : 'Create Account'}
          </button>
        </form>

        <div className="pt-sm border-t border-outline text-center">
          <p className="font-body text-body-sm text-on-surface-variant">
            Already have an account?
            <Link to="/auth/sign-in" className="font-label text-label-lg text-primary hover:underline ml-micro">
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </AuthShell>
  );
}
