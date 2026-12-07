-- RadiLens V2 Phase 4.2 Migration: Profile-Deletion Safety & R2 Object Metadata
-- Additive migration only; never modifies 202612070001_initial_radilens_schema.sql.

-- 1. Prevent ordinary clients from deleting user_profiles directly via PostgREST/RLS
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE DELETE ON public.user_profiles FROM authenticated;
  END IF;
END $$;

DROP POLICY IF EXISTS profiles_owner_all ON public.user_profiles;

DROP POLICY IF EXISTS profiles_owner_select ON public.user_profiles;
CREATE POLICY profiles_owner_select ON public.user_profiles
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS profiles_owner_insert ON public.user_profiles;
CREATE POLICY profiles_owner_insert ON public.user_profiles
  FOR INSERT
  WITH CHECK (user_id = auth.uid()::text);

DROP POLICY IF EXISTS profiles_owner_update ON public.user_profiles;
CREATE POLICY profiles_owner_update ON public.user_profiles
  FOR UPDATE
  USING (user_id = auth.uid()::text)
  WITH CHECK (user_id = auth.uid()::text);

-- 2. Prevent profile deletion from cascading into research, notification, or activity records
ALTER TABLE public.patients
  DROP CONSTRAINT IF EXISTS patients_user_id_fkey,
  ADD CONSTRAINT patients_user_id_fkey
    FOREIGN KEY (user_id) REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT;

ALTER TABLE public.notifications
  DROP CONSTRAINT IF EXISTS notifications_user_id_fkey,
  ADD CONSTRAINT notifications_user_id_fkey
    FOREIGN KEY (user_id) REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT;

ALTER TABLE public.activity_history
  DROP CONSTRAINT IF EXISTS activity_history_user_id_fkey,
  ADD CONSTRAINT activity_history_user_id_fkey
    FOREIGN KEY (user_id) REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT;

-- 3. Add R2 object metadata columns (provider + key + size_bytes already exist)
ALTER TABLE public.uploads
  ADD COLUMN IF NOT EXISTS content_type TEXT NOT NULL DEFAULT 'application/octet-stream';

ALTER TABLE public.artifact_metadata
  ADD COLUMN IF NOT EXISTS content_type TEXT NOT NULL DEFAULT 'image/png';

ALTER TABLE public.pdf_reports
  ADD COLUMN IF NOT EXISTS content_type TEXT NOT NULL DEFAULT 'application/pdf';
