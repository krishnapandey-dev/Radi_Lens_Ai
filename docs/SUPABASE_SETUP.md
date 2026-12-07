# Supabase Auth & PostgreSQL Setup Guide (Phase 4.1)

RadiLens uses one shared Supabase project for **Supabase Auth** and **Supabase PostgreSQL**, keeping the architecture identical across local development and later Oracle Cloud + Cloudflare Pages deployment. Binary storage (R2) is deferred to Phase 4.2.

---

## 1. Environment Files

- Backend (private): Copy `.env.example` to `.env` and fill in your Supabase URL, JWT verification settings, and PostgreSQL connection string (`DATABASE_URL`). Never commit `.env`.
- Frontend (publishable only): Copy `frontend-next/.env.example` to `frontend-next/.env.local` and set:
  - `VITE_API_BASE_URL=http://127.0.0.1:8000`
  - `VITE_SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co`
  - `VITE_SUPABASE_PUBLISHABLE_KEY=<your-publishable-key>`
  - `VITE_APP_URL=http://127.0.0.1:5173`
  - `VITE_ENABLE_GOOGLE_OAUTH=false` (set `true` only after configuring Google OAuth credentials in Supabase Dashboard -> Authentication -> Providers -> Google)

## 2. Database Migration & RLS

Apply the version-controlled SQL migration to your Supabase PostgreSQL database via the Supabase SQL Editor or `psql`:

```bash
psql "$DATABASE_URL" -f supabase/migrations/202612070001_initial_radilens_schema.sql
```

### RLS Security Summary
- Ordinary authenticated users (`radilens_current_user_id()`) can read/manage their own `user_profiles`, `user_preferences`, and `patients`.
- Ordinary clients have **read-only** RLS (`SELECT` own rows) on `authorized_reviewers`, `uploads`, `image_reviews`, `analysis_jobs`, `analysis_results`, `artifact_metadata`, `pdf_reports`, `notifications`, and `activity_history`—preventing direct client forgery of reviewer grants, image approvals, job statuses, or AI inference outputs.
- FastAPI connects server-side with `DATABASE_URL` and enforces explicit `user_id` ownership filtering on every query and mutation.

## 3. Assigning Trusted Reviewers (Server-Side Only)

Reviewer status cannot be granted via registration forms or `/api/v1/settings`. Grant reviewer permission explicitly via SQL (or trusted admin script):

```sql
INSERT INTO public.authorized_reviewers (user_id, granted_by, note, active)
VALUES ('<SUPABASE_USER_UUID>', 'admin@radilens.org', 'Board-certified research reviewer', true)
ON CONFLICT (user_id) DO UPDATE SET active = true, note = EXCLUDED.note;
```

## 4. Public SMTP, Redirects & Google OAuth Callbacks

Supabase's built-in shared email service is rate-limited for development only. Before public deployment:
1. Configure a custom SMTP provider in **Supabase Dashboard -> Project Settings -> Auth -> SMTP Settings** so sign-up confirmation and password reset links deliver reliably.
2. Add local and deployed URLs to **Authentication -> URL Configuration -> Redirect URLs**:
   - `http://127.0.0.1:5173/auth/verify-email`
   - `http://127.0.0.1:5173/auth/password-recovery`
   - `http://127.0.0.1:5173/dashboard`
   - `https://<your-cloudflare-pages-domain>/auth/verify-email`
   - `https://<your-cloudflare-pages-domain>/auth/password-recovery`
   - `https://<your-cloudflare-pages-domain>/dashboard`
3. When enabling **Google OAuth** in **Google Cloud Console -> Credentials -> OAuth 2.0 Client IDs -> Authorized redirect URIs**, register the Supabase Auth callback URL:
   - `https://<YOUR_PROJECT_REF>.supabase.co/auth/v1/callback`
   Then enable the Google provider in **Supabase Dashboard -> Authentication -> Providers -> Google** and set `VITE_ENABLE_GOOGLE_OAUTH=true` in `frontend-next/.env.local`.
