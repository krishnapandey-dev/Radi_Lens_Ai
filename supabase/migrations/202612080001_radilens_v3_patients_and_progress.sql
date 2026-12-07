-- RadiLens V3 additive migration:
-- 1. Conventional patient fields (full_name, age_years, gender) preserving existing patient_id & records.
-- 2. Durable job progress tracking columns on analysis_jobs.

ALTER TABLE public.patients
  ADD COLUMN IF NOT EXISTS full_name TEXT,
  ADD COLUMN IF NOT EXISTS age_years INTEGER CHECK (age_years IS NULL OR (age_years >= 0 AND age_years <= 130)),
  ADD COLUMN IF NOT EXISTS gender TEXT CHECK (gender IS NULL OR gender IN ('Female', 'Male', 'Other', 'Unspecified'));

ALTER TABLE public.analysis_jobs
  ADD COLUMN IF NOT EXISTS progress_pct INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS progress_stage TEXT,
  ADD COLUMN IF NOT EXISTS models_completed INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS models_total INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS explanations_completed INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS explanations_total INTEGER NOT NULL DEFAULT 0;
