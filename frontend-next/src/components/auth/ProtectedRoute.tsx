import type { ReactNode } from 'react';
import { Link, Navigate, useLocation } from 'react-router-dom';
import { AuthShell } from '../ui/AuthShell';
import { useAuth } from '../../context/AuthContext';

export function ProtectedRoute({
  children,
  requireOnboarding = true,
}: {
  children: ReactNode;
  requireOnboarding?: boolean;
}) {
  const { configured, loading, session, profile } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <AuthShell>
        <div className="bg-surface-card border border-outline rounded-md p-xl shadow-sm text-center">
          <p className="font-label text-label-lg text-on-surface">Verifying session…</p>
          <p className="font-body text-body-sm text-on-surface-variant mt-xs">
            Restoring authenticated RadiLens workspace state.
          </p>
        </div>
      </AuthShell>
    );
  }

  if (!configured) {
    return (
      <AuthShell>
        <section className="bg-surface-card border border-outline rounded-md p-xl shadow-sm flex flex-col gap-md">
          <h1 className="font-headline text-headline-md text-on-surface">
            Authentication Not Configured
          </h1>
          <p className="font-body text-body-sm text-on-surface-variant">
            Protected routes require Supabase Auth configuration (<code className="font-mono text-mono-sm">VITE_SUPABASE_URL</code> and <code className="font-mono text-mono-sm">VITE_SUPABASE_PUBLISHABLE_KEY</code>).
          </p>
          <div className="flex flex-wrap gap-sm">
            <Link
              to="/auth/sign-in"
              className="min-h-10 px-md py-xs rounded-sm bg-primary text-on-primary hover:bg-primary-hover font-label text-label-lg inline-flex items-center"
            >
              Go to Sign In
            </Link>
            <Link
              to="/"
              className="min-h-10 px-md py-xs rounded-sm border border-outline bg-surface-card text-on-surface hover:bg-surface-muted font-label text-label-lg inline-flex items-center"
            >
              Back to Home
            </Link>
          </div>
        </section>
      </AuthShell>
    );
  }

  if (!session) {
    return <Navigate to="/auth/sign-in" replace state={{ from: location.pathname }} />;
  }

  if (requireOnboarding && profile && !profile.onboarded_at) {
    return <Navigate to="/onboarding" replace />;
  }

  return <>{children}</>;
}
