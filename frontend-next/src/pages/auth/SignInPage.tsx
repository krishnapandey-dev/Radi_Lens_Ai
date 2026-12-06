import { AlertCircle, Eye, EyeOff } from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AuthShell } from '../../components/ui/AuthShell';

export function SignInPage() {
  const navigate = useNavigate();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [rememberSession, setRememberSession] = useState(true);
  const [emailError, setEmailError] = useState<string | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);
  const [authBanner, setAuthBanner] = useState<string | null>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    let valid = true;
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      setEmailError('Enter a valid email address.');
      valid = false;
    } else {
      setEmailError(null);
    }

    if (!password.trim()) {
      setPasswordError('Password is required.');
      valid = false;
    } else {
      setPasswordError(null);
    }

    if (!valid) {
      setAuthBanner('Check your email and password, or reset your password below.');
      return;
    }

    setAuthBanner(null);
    navigate('/dashboard');
  };

  return (
    <AuthShell>
      <div className="bg-surface-card border border-outline rounded-md p-lg sm:p-xl shadow-sm flex flex-col gap-lg">
        <div>
          <h1 className="font-headline text-headline-md text-on-surface mb-micro">Sign in to RadiLens</h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Access your individual research workspace and analysis history.
          </p>
        </div>

        {authBanner && (
          <div
            className="p-sm rounded-sm bg-error-container text-on-error-container border border-error/30 flex items-start gap-xs"
            role="alert"
          >
            <AlertCircle className="w-[18px] h-[18px] mt-micro shrink-0" aria-hidden="true" />
            <div className="font-body text-body-sm">
              <span className="font-semibold">Validation notice:</span> {authBanner}
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={() => setAuthBanner('Google OAuth integration will be connected in Phase 5 (Supabase Auth).')}
          className="w-full min-h-10 px-md py-xs rounded-sm bg-surface-card text-on-surface border border-outline hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary flex items-center justify-center gap-sm font-label text-label-lg transition-colors duration-state-change"
        >
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <path fill="#4285F4" d="M17.64 9.2c0-.637-.057-1.251-.164-1.84H9v3.481h4.844c-.209 1.125-.843 2.078-1.796 2.717v2.258h2.908c1.702-1.567 2.684-3.874 2.684-6.615z" />
            <path fill="#34A853" d="M9 18c2.43 0 4.467-.806 5.956-2.18l-2.908-2.259c-.806.54-1.837.86-3.048.86-2.344 0-4.328-1.584-5.036-3.711H.957v2.332A8.997 8.997 0 0 0 9 18z" />
            <path fill="#FBBC05" d="M3.964 10.71A5.41 5.41 0 0 1 3.682 9c0-.593.102-1.17.282-1.71V4.958H.957A8.996 8.996 0 0 0 0 9c0 1.452.348 2.827.957 4.042l3.007-2.332z" />
            <path fill="#EA4335" d="M9 3.58c1.321 0 2.508.454 3.44 1.345l2.582-2.58C13.463.891 11.426 0 9 0A8.997 8.997 0 0 0 .957 4.958L3.964 7.29C4.672 5.163 6.656 3.58 9 3.58z" />
          </svg>
          <span>Continue with Google</span>
        </button>

        <div className="relative flex items-center">
          <div className="flex-grow border-t border-outline" />
          <span className="px-sm font-label text-label-md text-text-muted">or sign in with email</span>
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
            <div className="flex items-center justify-between">
              <label htmlFor="signin-password" className="font-label text-label-md text-on-surface">
                Password
              </label>
              <Link to="/auth/password-recovery" className="font-label text-label-md text-primary hover:underline">
                Forgot password?
              </Link>
            </div>
            <div className="relative flex items-center">
              <input
                id="signin-password"
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete="current-password"
                required
                placeholder="Enter your password"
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
            {passwordError && (
              <span className="font-body text-body-sm text-error" role="alert">
                {passwordError}
              </span>
            )}
          </div>

          <label className="flex items-center gap-xs cursor-pointer">
            <input
              type="checkbox"
              checked={rememberSession}
              onChange={(e) => setRememberSession(e.target.checked)}
              className="rounded-xs border-outline-strong text-primary focus:ring-primary"
            />
            <span className="font-body text-body-sm text-on-surface-variant">Remember session on this device</span>
          </label>

          <button
            type="submit"
            className="w-full min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary font-label text-label-lg hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 transition-colors duration-state-change"
          >
            Sign In (Demo Workspace)
          </button>
        </form>

        <div className="pt-sm border-t border-outline flex flex-col gap-xs text-center">
          <p className="font-body text-body-sm text-on-surface-variant">
            New to RadiLens?
            <Link to="/auth/create-account" className="font-label text-label-lg text-primary hover:underline ml-micro">
              Create an account
            </Link>
          </p>
          <p className="font-body text-body-sm text-text-muted">
            Prototype UI prepared for Supabase Auth. No credentials are verified or stored in the browser.
          </p>
        </div>
      </div>
    </AuthShell>
  );
}
