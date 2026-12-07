-- RadiLens Phase 6 Security Hardening Migration:
-- Revoke direct anonymous access and direct Data API write grants across all application tables.
-- All application writes and file operations proceed exclusively through authenticated FastAPI endpoints.

DO $$
DECLARE
  tbl TEXT;
  app_tables TEXT[] := ARRAY[
    'user_profiles',
    'user_preferences',
    'authorized_reviewers',
    'patients',
    'uploads',
    'image_reviews',
    'analysis_jobs',
    'analysis_results',
    'artifact_metadata',
    'pdf_reports',
    'notifications',
    'activity_history',
    'pending_object_deletions'
  ];
BEGIN
  FOREACH tbl IN ARRAY app_tables LOOP
    EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', tbl);
    EXECUTE format('REVOKE ALL ON public.%I FROM PUBLIC', tbl);
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
      EXECUTE format('REVOKE ALL ON public.%I FROM anon', tbl);
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
      EXECUTE format('REVOKE INSERT, UPDATE, DELETE ON public.%I FROM authenticated', tbl);
    END IF;
  END LOOP;
END $$;
