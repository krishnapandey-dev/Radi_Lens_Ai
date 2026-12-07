import { createClient, type SupabaseClient } from '@supabase/supabase-js';

const supabaseUrl = (import.meta.env.VITE_SUPABASE_URL as string | undefined)?.trim() || '';
const supabaseKey =
  (import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY as string | undefined)?.trim() || '';

export const API_BASE_URL =
  ((import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() || 'http://127.0.0.1:8000').replace(
    /\/+$/,
    '',
  );

export const APP_BASE_URL =
  ((import.meta.env.VITE_APP_URL as string | undefined)?.trim() ||
    (typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:5173')).replace(
    /\/+$/,
    '',
  );

export const isSupabaseConfigured = Boolean(supabaseUrl && supabaseKey);
export const isGoogleOAuthEnabled =
  isSupabaseConfigured &&
  String(import.meta.env.VITE_ENABLE_GOOGLE_OAUTH || 'false').toLowerCase() === 'true';

export function getAuthRedirectUrl(path: string): string {
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${APP_BASE_URL}${cleanPath}`;
}

export const supabase: SupabaseClient | null = isSupabaseConfigured
  ? createClient(supabaseUrl, supabaseKey, {
      auth: {
        autoRefreshToken: true,
        persistSession: true,
        detectSessionInUrl: true,
      },
    })
  : null;
