# RadiLens production deployment: Cloudflare Pages, Render and Google Cloud Run

Current production architecture (owner-confirmed 10 December 2026): Cloudflare Pages hosts the React frontend; Render hosts the FastAPI orchestration API; Google Cloud Run hosts the private CPU inference container. Supabase provides identity and PostgreSQL; Cloudflare R2 provides private object storage. Oracle VM artifacts and the Hugging Face adapter are retained for historical/alternative use only. No zero-cost guarantee is made.

## 1. Google Cloud Run inference

- Build the Linux amd64 container using `Dockerfile.inference`. The private build context must include the four verified classifier checkpoints and both TorchXRayVision weights under `models/txrv/`. Never commit checkpoints, credentials or patient data to Git or public registries.
- Run `python scripts/verify_models.py` in the trusted local environment before packaging. Build with `docker build --platform linux/amd64 -f Dockerfile.inference -t "$IMAGE_URI" .` where IMAGE_URI is the authorized private Artifact Registry image URI.
- Push the verified image to the private registry and deploy it to Cloud Run using the existing project/service/region. The container binds to `PORT` (default 8080), runs a single Uvicorn worker and uses CPU model caching. Size memory, CPU, concurrency and request timeout against measured inference latency; the exact live settings are not stored in this repository.
- Require IAM authentication (no unauthenticated public invocation). Grant only the dedicated Render invoker identity `roles/run.invoker` on the service. Keep application tokens and signing secrets in secret-backed configuration; do not embed them in the image.
- Configure `RADILENS_INFERENCE_TOKEN` and `RADILENS_REVIEW_SIGNING_SECRET` on Cloud Run, matching Render. The service verifies the application bearer token and digest-bound HMAC review approvals.
- Record the canonical HTTPS service URL privately. The Render adapter uses the URL as the IAM ID-token audience and sends the identity token in `X-Serverless-Authorization`, preserving the application bearer token in `Authorization`.

## 2. Render API

Use `render.yaml`, `requirements-render.txt` and the existing service at https://radilens-backend.onrender.com. Set:

| Variable | Value / source |
|---|---|
| RADILENS_ENV | production |
| RADILENS_INFERENCE_MODE | remote_http |
| RADILENS_INFERENCE_URL | Existing canonical Cloud Run HTTPS service URL |
| RADILENS_INFERENCE_TOKEN | Same secret as Cloud Run |
| RADILENS_INFERENCE_TIMEOUT_SECONDS | 600 (blueprint default; coordinate with service timeout) |
| RADILENS_CLOUD_RUN_INVOKER_CREDENTIALS | Private service-account JSON used by the existing IAM adapter; restrict and rotate |
| RADILENS_REVIEW_SIGNING_SECRET | Same secret as Cloud Run |
| RADILENS_AUTH_MODE | supabase |
| RADILENS_ENABLE_LOCAL_OPERATOR_MODE | false |
| RADILENS_STORAGE_PROVIDER | r2 |

Also populate Supabase JWT issuer/JWKS/audience, DATABASE_URL, R2 credentials and allowed frontend origins as documented in `render.yaml`. The Render API uses HTTPX and google-auth; it does not load PyTorch checkpoints. Keep existing live secrets intact and verify all required values are present before any blueprint sync or redeploy. Do not run two independent workers against the same job queue unless coordinated.

## 3. Cloudflare Pages

- Repository: `krishnapandey-dev/Radi_Lens_Ai`, branch `main`.
- Root: `frontend-next`; build: `npm run build`; output: `dist`.
- Public variables: `VITE_API_BASE_URL=https://radilens-backend.onrender.com`, `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY`.
- Production frontend: https://radi-lens-ai.pages.dev. Never expose inference, R2 or database credentials to the browser.

## 4. Supabase and R2

Apply the repository migrations in order and verify RLS, authentication, email redirects and cross-account isolation. Restrict the private R2 bucket to the server identity and verify authenticated artifact retrieval. See [Supabase setup](../docs/SUPABASE_SETUP.md) and [R2 setup](../docs/R2_SETUP.md).

## 5. Release verification

- Confirm Render `/api/v1/health` responds and reports remote HTTP inference; check model registry and capabilities.
- Verify IAM denial without a valid invoker token and application denial without the shared bearer token using a non-patient test request.
- Run the full backend tests and frontend typecheck/lint/build. Verify a designated research account can submit a reviewed test radiograph, retrieve results/artifacts and export a report, and a second account cannot access them.
- Archive test outputs, checkpoint hashes, image digest, deployed revision, Cloud Run region/resource configuration and smoke-test evidence. Owner-reported live operation is not a substitute for independent runtime or clinical validation.
- Retain the previous working Cloud Run revision and Render configuration for rollback. Do not change live resources or secret values merely to align the repository documentation.

Research use only; no clinical validation or clinical deployment certification is claimed.
