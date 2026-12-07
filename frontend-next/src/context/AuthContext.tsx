import type { Session, User } from '@supabase/supabase-js';
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react';
import {
  API_BASE_URL,
  getAuthRedirectUrl,
  isGoogleOAuthEnabled,
  isSupabaseConfigured,
  supabase,
} from '../lib/supabaseClient';

export interface AuthenticatedProfile {
  user_id: string;
  email: string;
  display_name: string;
  institution: string;
  research_role: string;
  is_reviewer: boolean;
  onboarded_at: string | null;
  auth_source: 'supabase_jwt' | 'local_operator';
}

interface AuthResult {
  error: string | null;
  requiresEmailConfirmation?: boolean;
}

interface AuthContextValue {
  configured: boolean;
  googleOAuthEnabled: boolean;
  loading: boolean;
  session: Session | null;
  user: User | null;
  profile: AuthenticatedProfile | null;
  passwordRecoveryPending: boolean;
  clearPasswordRecovery: () => void;
  signInWithEmail: (email: string, password: string) => Promise<AuthResult>;
  signUpWithEmail: (email: string, password: string) => Promise<AuthResult>;
  resendVerification: (email: string) => Promise<AuthResult>;
  sendPasswordReset: (email: string) => Promise<AuthResult>;
  updatePassword: (newPassword: string) => Promise<AuthResult>;
  signInWithGoogle: () => Promise<AuthResult>;
  completeOnboarding: (input: {
    displayName: string;
    institution: string;
    researchRole: string;
  }) => Promise<AuthResult>;
  signOut: () => Promise<void>;
  refreshProfile: (accessToken?: string) => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [loading, setLoading] = useState<boolean>(isSupabaseConfigured);
  const [session, setSession] = useState<Session | null>(null);
  const [profile, setProfile] = useState<AuthenticatedProfile | null>(null);
  const [passwordRecoveryPending, setPasswordRecoveryPending] = useState(false);

  const fetchBackendProfile = useCallback(async (accessToken: string, fallbackUser: User) => {
    try {
      const resp = await fetch(`${API_BASE_URL}/api/v1/auth/me`, {
        headers: { Authorization: `Bearer ${accessToken}` },
      });
      if (resp.ok) {
        const data = (await resp.json()) as AuthenticatedProfile;
        setProfile(data);
        return;
      }
    } catch {
      // Fallback to Supabase user metadata if FastAPI backend is temporarily unreachable
    }
    const meta = (fallbackUser.user_metadata || {}) as Record<string, unknown>;
    setProfile({
      user_id: fallbackUser.id,
      email: fallbackUser.email ?? '',
      display_name:
        typeof meta.display_name === 'string' && meta.display_name
          ? meta.display_name
          : (fallbackUser.email?.split('@')[0] ?? 'Researcher'),
      institution: typeof meta.institution === 'string' ? meta.institution : '',
      research_role: typeof meta.research_role === 'string' ? meta.research_role : '',
      is_reviewer: false,
      onboarded_at: typeof meta.onboarded_at === 'string' ? meta.onboarded_at : null,
      auth_source: 'supabase_jwt',
    });
  }, []);

  useEffect(() => {
    if (!supabase) {
      setLoading(false);
      return;
    }

    let mounted = true;
    void supabase.auth.getSession().then(async ({ data }) => {
      if (!mounted) return;
      setSession(data.session);
      if (data.session?.access_token && data.session.user) {
        await fetchBackendProfile(data.session.access_token, data.session.user);
      }
      if (mounted) setLoading(false);
    });

    const { data: sub } = supabase.auth.onAuthStateChange((event, nextSession) => {
      if (!mounted) return;
      setSession(nextSession);
      if (event === 'PASSWORD_RECOVERY') {
        setPasswordRecoveryPending(true);
      }
      if (nextSession?.access_token && nextSession.user) {
        void fetchBackendProfile(nextSession.access_token, nextSession.user);
      } else {
        setProfile(null);
      }
      setLoading(false);
    });

    return () => {
      mounted = false;
      sub.subscription.unsubscribe();
    };
  }, [fetchBackendProfile]);

  const signInWithEmail = async (email: string, password: string): Promise<AuthResult> => {
    if (!supabase) {
      return {
        error: 'Supabase Auth is not configured (set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY).',
      };
    }
    const { data, error } = await supabase.auth.signInWithPassword({ email, password });
    if (error) return { error: error.message };
    if (data.session?.access_token && data.user) {
      await fetchBackendProfile(data.session.access_token, data.user);
    }
    return { error: null };
  };

  const signUpWithEmail = async (email: string, password: string): Promise<AuthResult> => {
    if (!supabase) {
      return {
        error: 'Supabase Auth is not configured (set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY).',
      };
    }
    const { data, error } = await supabase.auth.signUp({
      email,
      password,
      options: {
        emailRedirectTo: getAuthRedirectUrl('/auth/verify-email'),
      },
    });
    if (error) return { error: error.message };
    return {
      error: null,
      requiresEmailConfirmation: !data.session,
    };
  };

  const resendVerification = async (email: string): Promise<AuthResult> => {
    if (!supabase) {
      return { error: 'Supabase Auth is not configured.' };
    }
    const { error } = await supabase.auth.resend({
      type: 'signup',
      email,
      options: { emailRedirectTo: getAuthRedirectUrl('/auth/verify-email') },
    });
    return { error: error ? error.message : null };
  };

  const sendPasswordReset = async (email: string): Promise<AuthResult> => {
    if (!supabase) {
      return { error: 'Supabase Auth is not configured.' };
    }
    const { error } = await supabase.auth.resetPasswordForEmail(email, {
      redirectTo: getAuthRedirectUrl('/auth/password-recovery'),
    });
    return { error: error ? error.message : null };
  };

  const updatePassword = async (newPassword: string): Promise<AuthResult> => {
    if (!supabase) {
      return { error: 'Supabase Auth is not configured.' };
    }
    const { error } = await supabase.auth.updateUser({ password: newPassword });
    if (!error) setPasswordRecoveryPending(false);
    return { error: error ? error.message : null };
  };

  const signInWithGoogle = async (): Promise<AuthResult> => {
    if (!supabase || !isGoogleOAuthEnabled) {
      return {
        error: 'Google OAuth is unavailable until configured in Supabase Dashboard and enabled via VITE_ENABLE_GOOGLE_OAUTH=true.',
      };
    }
    const { error } = await supabase.auth.signInWithOAuth({
      provider: 'google',
      options: { redirectTo: getAuthRedirectUrl('/dashboard') },
    });
    return { error: error ? error.message : null };
  };

  const completeOnboarding: AuthContextValue['completeOnboarding'] = async ({
    displayName,
    institution,
    researchRole,
  }) => {
    if (!supabase || !session?.access_token) {
      return { error: 'An active authenticated session is required to complete onboarding.' };
    }
    try {
      const resp = await fetch(`${API_BASE_URL}/api/v1/auth/onboarding`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${session.access_token}`,
        },
        body: JSON.stringify({
          display_name: displayName,
          institution,
          research_role: researchRole,
        }),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => null)) as { detail?: string } | null;
        return { error: body?.detail ?? `Failed to save onboarding profile (HTTP ${resp.status}).` };
      }
      const savedProfile = (await resp.json()) as AuthenticatedProfile;
      setProfile(savedProfile);
      await supabase.auth.updateUser({
        data: {
          display_name: savedProfile.display_name,
          institution: savedProfile.institution,
          research_role: savedProfile.research_role,
          onboarded_at: savedProfile.onboarded_at,
        },
      });
      return { error: null };
    } catch {
      return {
        error: 'Unable to reach the RadiLens API server to save your research profile.',
      };
    }
  };

  const signOut = async () => {
    setSession(null);
    setProfile(null);
    if (supabase) {
      await supabase.auth.signOut();
    }
  };

  const refreshProfile = async (accessToken?: string) => {
    const token = accessToken ?? session?.access_token;
    const u = session?.user;
    if (token && u) {
      await fetchBackendProfile(token, u);
    }
  };

  return (
    <AuthContext.Provider
      value={{
        configured: isSupabaseConfigured,
        googleOAuthEnabled: isGoogleOAuthEnabled,
        loading,
        session,
        user: session?.user ?? null,
        profile,
        passwordRecoveryPending,
        clearPasswordRecovery: () => setPasswordRecoveryPending(false),
        signInWithEmail,
        signUpWithEmail,
        resendVerification,
        sendPasswordReset,
        updatePassword,
        signInWithGoogle,
        completeOnboarding,
        signOut,
        refreshProfile,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
