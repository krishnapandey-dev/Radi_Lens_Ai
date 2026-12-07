import { useEffect, useState } from 'react';
import { ApiError, fetchAuthenticatedObjectUrl } from '../services/apiClient';

interface AuthenticatedImageState {
  objectUrl: string | null;
  loading: boolean;
  error: string | null;
}

/**
 * Fetches a private backend image endpoint using the authenticated Supabase session
 * and automatically revokes the temporary blob URL on path change or unmount.
 */
export function useAuthenticatedImage(path: string | null | undefined): AuthenticatedImageState {
  const [state, setState] = useState<AuthenticatedImageState>({
    objectUrl: null,
    loading: Boolean(path),
    error: null,
  });

  useEffect(() => {
    if (!path) {
      setState({ objectUrl: null, loading: false, error: null });
      return;
    }

    const controller = new AbortController();
    let revokeCurrent: (() => void) | null = null;
    setState({ objectUrl: null, loading: true, error: null });

    fetchAuthenticatedObjectUrl(path, { signal: controller.signal })
      .then(({ objectUrl, revoke }) => {
        if (controller.signal.aborted) {
          revoke();
          return;
        }
        revokeCurrent = revoke;
        setState({ objectUrl, loading: false, error: null });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : 'Failed to load authenticated image.';
        setState({ objectUrl: null, loading: false, error: msg });
      });

    return () => {
      controller.abort();
      if (revokeCurrent) {
        revokeCurrent();
      }
    };
  }, [path]);

  return state;
}
