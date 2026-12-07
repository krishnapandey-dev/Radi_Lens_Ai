-- RadiLens V2 Phase 4.1 Production PostgreSQL + Supabase RLS Schema
-- Uses Supabase `auth.uid()::text` exclusively (no test-only identity fallbacks).

-- 1. User Profiles
CREATE TABLE IF NOT EXISTS public.user_profiles (
  user_id TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  display_name TEXT NOT NULL,
  institution TEXT NOT NULL DEFAULT '',
  research_role TEXT NOT NULL DEFAULT '',
  onboarded_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. User Preferences
CREATE TABLE IF NOT EXISTS public.user_preferences (
  user_id TEXT PRIMARY KEY REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
  default_mode TEXT NOT NULL DEFAULT 'comparative' CHECK (default_mode IN ('quick', 'detailed', 'comparative')),
  preferred_model TEXT NOT NULL DEFAULT 'densenet121' CHECK (preferred_model IN ('resnet18', 'densenet121', 'vgg16', 'davit_tiny')),
  default_xai TEXT NOT NULL DEFAULT 'gradcam' CHECK (default_xai IN ('gradcam', 'gradcam_plus', 'lime', 'shap')),
  notify_analysis_complete BOOLEAN NOT NULL DEFAULT true,
  notify_disagreement BOOLEAN NOT NULL DEFAULT true,
  notify_report_ready BOOLEAN NOT NULL DEFAULT true,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT chk_quick_mode_gradcam CHECK (default_mode <> 'quick' OR default_xai = 'gradcam')
);

-- 3. Server-Assigned Authorized Reviewers (protected by RESTRICT against profile cascade)
CREATE TABLE IF NOT EXISTS public.authorized_reviewers (
  user_id TEXT PRIMARY KEY REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT,
  granted_by TEXT NOT NULL,
  note TEXT,
  active BOOLEAN NOT NULL DEFAULT true,
  granted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4. Pseudonymous Patient Records (unique alias per user workspace)
CREATE TABLE IF NOT EXISTS public.patients (
  user_id TEXT NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
  patient_id TEXT NOT NULL,
  age_band TEXT NOT NULL DEFAULT 'Unspecified',
  sex TEXT NOT NULL DEFAULT 'Unspecified' CHECK (sex IN ('F', 'M', 'Unspecified')),
  cohort TEXT,
  notes TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'Active' CHECK (status IN ('Active', 'Archived')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (user_id, patient_id)
);

CREATE INDEX IF NOT EXISTS idx_patients_user_updated ON public.patients (user_id, updated_at DESC);

-- 5. Uploaded Image Metadata (protected by RESTRICT against profile cascade; R2-ready)
CREATE TABLE IF NOT EXISTS public.uploads (
  upload_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT,
  original_filename TEXT NOT NULL,
  storage_provider TEXT NOT NULL DEFAULT 'local' CHECK (storage_provider IN ('local', 'r2')),
  storage_key TEXT NOT NULL,
  detected_format TEXT NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  size_bytes BIGINT NOT NULL,
  sha256 TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (user_id, upload_id)
);

CREATE INDEX IF NOT EXISTS idx_uploads_user_created ON public.uploads (user_id, created_at DESC);

-- 6. Trusted Image Review Records (server/reviewer-managed only, SHA-256 bound)
CREATE TABLE IF NOT EXISTS public.image_reviews (
  review_id TEXT PRIMARY KEY,
  upload_id TEXT NOT NULL,
  owner_user_id TEXT NOT NULL,
  reviewer_user_id TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
  expected_sha256 TEXT NOT NULL,
  note TEXT,
  reviewed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  FOREIGN KEY (owner_user_id, upload_id) REFERENCES public.uploads(user_id, upload_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_image_reviews_upload_time ON public.image_reviews (upload_id, reviewed_at DESC);

-- 7. Analysis Jobs & Preserved Request Configuration (protected by RESTRICT against profile cascade)
CREATE TABLE IF NOT EXISTS public.analysis_jobs (
  analysis_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE RESTRICT,
  upload_id TEXT NOT NULL,
  patient_id TEXT,
  job_status TEXT NOT NULL CHECK (job_status IN ('queued', 'running', 'completed', 'partial_success', 'failed')),
  submitted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  started_at TIMESTAMPTZ,
  completed_at TIMESTAMPTZ,
  request_config JSONB NOT NULL DEFAULT '{}'::jsonb,
  error TEXT,
  UNIQUE (user_id, analysis_id),
  FOREIGN KEY (user_id, upload_id) REFERENCES public.uploads(user_id, upload_id) ON DELETE RESTRICT,
  FOREIGN KEY (user_id, patient_id) REFERENCES public.patients(user_id, patient_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_analysis_jobs_user_submitted ON public.analysis_jobs (user_id, submitted_at DESC);
CREATE INDEX IF NOT EXISTS idx_analysis_jobs_patient ON public.analysis_jobs (user_id, patient_id);

-- 8. Analysis Results (server-managed JSONB scientific payload)
CREATE TABLE IF NOT EXISTS public.analysis_results (
  analysis_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('success', 'partial_success', 'failed')),
  result_payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  FOREIGN KEY (user_id, analysis_id) REFERENCES public.analysis_jobs(user_id, analysis_id) ON DELETE CASCADE
);

-- 9. Artifact Metadata (no binaries stored in DB; R2-ready storage_key)
CREATE TABLE IF NOT EXISTS public.artifact_metadata (
  artifact_id TEXT PRIMARY KEY,
  analysis_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  label TEXT NOT NULL,
  model_id TEXT,
  technique TEXT,
  target_class TEXT,
  media_type TEXT NOT NULL DEFAULT 'image/png',
  storage_provider TEXT NOT NULL DEFAULT 'local' CHECK (storage_provider IN ('local', 'r2')),
  storage_key TEXT NOT NULL,
  size_bytes BIGINT NOT NULL DEFAULT 0,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  FOREIGN KEY (user_id, analysis_id) REFERENCES public.analysis_jobs(user_id, analysis_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_artifact_metadata_analysis ON public.artifact_metadata (user_id, analysis_id);

-- 10. PDF Report Records
CREATE TABLE IF NOT EXISTS public.pdf_reports (
  report_id TEXT PRIMARY KEY,
  analysis_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  patient_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('ready', 'failed')),
  storage_provider TEXT NOT NULL DEFAULT 'local' CHECK (storage_provider IN ('local', 'r2')),
  storage_key TEXT NOT NULL,
  size_bytes BIGINT NOT NULL DEFAULT 0,
  error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  FOREIGN KEY (user_id, analysis_id) REFERENCES public.analysis_jobs(user_id, analysis_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pdf_reports_user_updated ON public.pdf_reports (user_id, updated_at DESC);

-- 11. Notifications
CREATE TABLE IF NOT EXISTS public.notifications (
  notification_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  timestamp TIMESTAMPTZ NOT NULL DEFAULT now(),
  read BOOLEAN NOT NULL DEFAULT false,
  related_id TEXT,
  link_to TEXT
);

CREATE INDEX IF NOT EXISTS idx_notifications_user_time ON public.notifications (user_id, timestamp DESC);

-- 12. Activity History (server-generated audit log)
CREATE TABLE IF NOT EXISTS public.activity_history (
  event_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
  timestamp_utc TIMESTAMPTZ NOT NULL DEFAULT now(),
  event TEXT NOT NULL,
  context TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('Completed', 'Saved', 'Verified', 'Failed'))
);

CREATE INDEX IF NOT EXISTS idx_activity_history_user_time ON public.activity_history (user_id, timestamp_utc DESC);

-- ---------------------------------------------------------------------------
-- Explicit Database Grants (Least Privilege for PostgREST / Supabase Roles)
-- ---------------------------------------------------------------------------

REVOKE ALL ON
  public.user_profiles,
  public.user_preferences,
  public.authorized_reviewers,
  public.patients,
  public.uploads,
  public.image_reviews,
  public.analysis_jobs,
  public.analysis_results,
  public.artifact_metadata,
  public.pdf_reports,
  public.notifications,
  public.activity_history
FROM PUBLIC;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON
      public.user_profiles,
      public.user_preferences,
      public.authorized_reviewers,
      public.patients,
      public.uploads,
      public.image_reviews,
      public.analysis_jobs,
      public.analysis_results,
      public.artifact_metadata,
      public.pdf_reports,
      public.notifications,
      public.activity_history
    FROM anon;
  END IF;

  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON
      public.authorized_reviewers,
      public.uploads,
      public.image_reviews,
      public.analysis_jobs,
      public.analysis_results,
      public.artifact_metadata,
      public.pdf_reports,
      public.notifications,
      public.activity_history
    FROM authenticated;

    GRANT SELECT, INSERT, UPDATE, DELETE ON
      public.user_profiles,
      public.user_preferences,
      public.patients
    TO authenticated;

    GRANT SELECT ON
      public.authorized_reviewers,
      public.uploads,
      public.image_reviews,
      public.analysis_jobs,
      public.analysis_results,
      public.artifact_metadata,
      public.pdf_reports,
      public.notifications,
      public.activity_history
    TO authenticated;
  END IF;
END $$;

-- ---------------------------------------------------------------------------
-- Row-Level Security (RLS) using Supabase `auth.uid()::text`
-- ---------------------------------------------------------------------------

ALTER TABLE public.user_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.authorized_reviewers ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.patients ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.uploads ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.image_reviews ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.artifact_metadata ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.pdf_reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.notifications ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.activity_history ENABLE ROW LEVEL SECURITY;

-- Profiles & preferences: owner read/write
DROP POLICY IF EXISTS profiles_owner_all ON public.user_profiles;
CREATE POLICY profiles_owner_all ON public.user_profiles
  FOR ALL
  USING (user_id = auth.uid()::text)
  WITH CHECK (user_id = auth.uid()::text);

DROP POLICY IF EXISTS preferences_owner_all ON public.user_preferences;
CREATE POLICY preferences_owner_all ON public.user_preferences
  FOR ALL
  USING (user_id = auth.uid()::text)
  WITH CHECK (user_id = auth.uid()::text);

-- Authorized reviewers: owner read-only; NO client insert/update/delete
DROP POLICY IF EXISTS reviewers_read_own ON public.authorized_reviewers;
CREATE POLICY reviewers_read_own ON public.authorized_reviewers
  FOR SELECT
  USING (user_id = auth.uid()::text);

-- Patients: owner isolated CRUD
DROP POLICY IF EXISTS patients_owner_all ON public.patients;
CREATE POLICY patients_owner_all ON public.patients
  FOR ALL
  USING (user_id = auth.uid()::text)
  WITH CHECK (user_id = auth.uid()::text);

-- Uploads & trusted reviews: owner read only via RLS
DROP POLICY IF EXISTS uploads_owner_select ON public.uploads;
CREATE POLICY uploads_owner_select ON public.uploads
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS image_reviews_owner_select ON public.image_reviews;
CREATE POLICY image_reviews_owner_select ON public.image_reviews
  FOR SELECT
  USING (owner_user_id = auth.uid()::text);

-- Analysis jobs, results & artifacts: owner read only
DROP POLICY IF EXISTS analysis_jobs_owner_select ON public.analysis_jobs;
CREATE POLICY analysis_jobs_owner_select ON public.analysis_jobs
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS analysis_results_owner_select ON public.analysis_results;
CREATE POLICY analysis_results_owner_select ON public.analysis_results
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS artifact_metadata_owner_select ON public.artifact_metadata;
CREATE POLICY artifact_metadata_owner_select ON public.artifact_metadata
  FOR SELECT
  USING (user_id = auth.uid()::text);

-- Reports, notifications & activity: owner read only
DROP POLICY IF EXISTS pdf_reports_owner_select ON public.pdf_reports;
CREATE POLICY pdf_reports_owner_select ON public.pdf_reports
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS notifications_owner_select ON public.notifications;
CREATE POLICY notifications_owner_select ON public.notifications
  FOR SELECT
  USING (user_id = auth.uid()::text);

DROP POLICY IF EXISTS activity_history_owner_select ON public.activity_history;
CREATE POLICY activity_history_owner_select ON public.activity_history
  FOR SELECT
  USING (user_id = auth.uid()::text);
