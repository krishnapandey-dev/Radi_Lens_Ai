import { useQueryClient } from '@tanstack/react-query';
import type { Session, User } from '@supabase/supabase-js';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import {
  API_BASE_URL,
  getAuthRedirectUrl,
  isGoogleOAuthEnabled,
  isSupabaseConfigured,
  supabase,
} from '../lib/supabaseClient';
import { registerSessionExpiredListener } from '../services/apiClient';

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

export type ProfileStatus = 'idle' | 'loading' | 'ready' | 'error' | 'expired';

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
  profileStatus: ProfileStatus;
  profileError: string | null;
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
  const [profileStatus, setProfileStatus] = useState<ProfileStatus>('idle');
  const [profileError, setProfileError] = useState<string | null>(null);
  const [passwordRecoveryPending, setPasswordRecoveryPending] = useState(false);

  const queryClient = useQueryClient();
  const requestSeqRef = useRef(0);
  const activeUserIdRef = useRef<string | null>(null);

  const clearProfileState = useCallback(() => {
    requestSeqRef.current += 1;
    activeUserIdRef.current = null;
    setProfile(null);
    setProfileStatus('idle');
    setProfileError(null);
    queryClient.clear();
  }, [queryClient]);

  useEffect(() => {
    registerSessionExpiredListener(() => {
      setProfile(null);
      setProfileStatus('expired');
      setProfileError('Your authentication session expired or was rejected by the server.');
      queryClient.clear();
    });
    return () => registerSessionExpiredListener(null);
  }, [queryClient]);

  const fetchBackendProfile = useCallback(async (accessToken: string, expectedUserId: string) => {
    const prevUserId = activeUserIdRef.current;
    if (prevUserId && prevUserId !== expectedUserId) {
      queryClient.clear();
    }
    const seq = ++requestSeqRef.current;
    activeUserIdRef.current = expectedUserId;
    setProfileStatus('loading');
    setProfileError(null);

    try {
      const resp = await fetch(`${API_BASE_URL}/api/v1/auth/me`, {
        headers: { Authorization: `Bearer ${accessToken}` },
      });

      // Discard stale responses if user logged out or switched accounts while request was in flight
      if (seq !== requestSeqRef.current || activeUserIdRef.current !== expectedUserId) {
        return;
      }

      if (resp.status === 401) {
        setProfile(null);
        setProfileStatus('expired');
        setProfileError('Your authentication session expired or was rejected by the server.');
        return;
      }

      if (!resp.ok) {
        const body = (await resp.json().catch(() => null)) as { detail?: string } | null;
        setProfile(null);
        setProfileStatus('error');
        setProfileError(
          body?.detail ?? `Failed to load authoritative workspace profile (HTTP ${resp.status}).`,
        );
        return;
      }

      const data = (await resp.json()) as AuthenticatedProfile;
      if (seq !== requestSeqRef.current || activeUserIdRef.current !== expectedUserId) {
        return;
      }
      if (data.user_id !== expectedUserId) {
        setProfile(null);
        setProfileStatus('error');
        setProfileError('Authenticated profile identity mismatch.');
        return;
      }

      setProfile(data);
      setProfileStatus('ready');
      setProfileError(null);
    } catch {
      if (seq !== requestSeqRef.current || activeUserIdRef.current !== expectedUserId) {
        return;
      }
      setProfile(null);
      setProfileStatus('error');
      setProfileError(
        'Unable to reach the RadiLens API server to verify your authoritative workspace profile.',
      );
    }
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
        await fetchBackendProfile(data.session.access_token, data.session.user.id);
      } else {
        clearProfileState();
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
        void fetchBackendProfile(nextSession.access_token, nextSession.user.id);
      } else {
        clearProfileState();
      }
      setLoading(false);
    });

    return () => {
      mounted = false;
      sub.subscription.unsubscribe();
    };
  }, [clearProfileState, fetchBackendProfile]);

  const signInWithEmail = async (email: string, password: string): Promise<AuthResult> => {
    if (!supabase) {
      return {
        error: 'Supabase Auth is not configured (set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY).',
      };
    }
    const { data, error } = await supabase.auth.signInWithPassword({ email, password });
    if (error) return { error: error.message };
    if (data.session?.access_token && data.user) {
      await fetchBackendProfile(data.session.access_token, data.user.id);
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
        error:
          'Google OAuth is unavailable until configured in Supabase Dashboard and enabled via VITE_ENABLE_GOOGLE_OAUTH=true.',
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
    if (!supabase || !session?.access_token || !session.user) {
      return { error: 'An active authenticated session is required to complete onboarding.' };
    }
    const expectedUid = session.user.id;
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
      if (resp.status === 401) {
        setProfile(null);
        setProfileStatus('expired');
        return { error: 'Session expired. Please sign in again.' };
      }
      if (!resp.ok) {
        const body = (await resp.json().catch(() => null)) as { detail?: string } | null;
        return { error: body?.detail ?? `Failed to save onboarding profile (HTTP ${resp.status}).` };
      }
      const savedProfile = (await resp.json()) as AuthenticatedProfile;
      if (activeUserIdRef.current === expectedUid) {
        setProfile(savedProfile);
        setProfileStatus('ready');
        setProfileError(null);
      }
      return { error: null };
    } catch {
      return {
        error: 'Unable to reach the RadiLens API server to save your research profile.',
      };
    }
  };

  const signOut = async () => {
    clearProfileState();
    setSession(null);
    if (supabase) {
      await supabase.auth.signOut();
    }
  };

  const refreshProfile = async (accessToken?: string) => {
    const token = accessToken ?? session?.access_token;
    const u = session?.user;
    if (token && u) {
      await fetchBackendProfile(token, u.id);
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
        profileStatus,
        profileError,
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
