-- RadiLens V3 additive migration:
-- Bind automatic upload validation decisions to SHA-256 digest, verification method, and policy version,
-- while preserving historical human reviewer approval records.

ALTER TABLE public.uploads
  ADD COLUMN IF NOT EXISTS validation_status TEXT NOT NULL DEFAULT 'pending_review'
    CHECK (validation_status IN ('auto_accepted', 'auto_rejected', 'pending_review', 'approved', 'rejected')),
  ADD COLUMN IF NOT EXISTS validation_source TEXT NOT NULL DEFAULT 'pending'
    CHECK (validation_source IN ('auto_policy', 'human_reviewer', 'pending')),
  ADD COLUMN IF NOT EXISTS validation_method TEXT,
  ADD COLUMN IF NOT EXISTS validation_policy_version TEXT,
  ADD COLUMN IF NOT EXISTS validated_sha256 TEXT,
  ADD COLUMN IF NOT EXISTS validation_message TEXT;
