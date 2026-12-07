-- RadiLens Phase 5.1 additive migration:
-- Recoverable object deletion queue for failed R2 deletes / failed-write compensation.

CREATE TABLE IF NOT EXISTS public.pending_object_deletions (
  deletion_id TEXT PRIMARY KEY,
  storage_key TEXT NOT NULL,
  reason TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_attempt_at TIMESTAMPTZ
);

ALTER TABLE public.pending_object_deletions ENABLE ROW LEVEL SECURITY;

-- Backend service-only table: no client/authenticated grants.
REVOKE ALL ON public.pending_object_deletions FROM PUBLIC;
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    EXECUTE 'REVOKE ALL ON public.pending_object_deletions FROM authenticated';
  END IF;
END $$;
