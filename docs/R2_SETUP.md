# Cloudflare R2 Private Object Storage Setup (Phase 4.2)

RadiLens uses a single private Cloudflare R2 Standard bucket (`radilens-private`) for persistent binary storage across local development and Oracle Cloud deployment:
- **Stored in R2**: Original uploaded radiographs, EXIF-normalized images, lung segmentation masks/overlays, Grad-CAM/Grad-CAM++/LIME/SHAP artifacts, and generated A4 PDF reports.
- **Kept on local/VM disk**: PyTorch `.pth` model checkpoints (`models/`). Never upload model weights to R2.
- **Bucket privacy**: Keep `radilens-private` completely private (no public bucket URL or custom public domain). FastAPI verifies JWT identity and PostgreSQL ownership before streaming objects.

---

## 1. Create Bucket & API Token in Cloudflare Dashboard

1. Open **Cloudflare Dashboard → R2 Object Storage → Create bucket**:
   - Name: `radilens-private`
   - Storage class: **Standard**
   - Public access: **Disabled**
2. Open **R2 Object Storage → Manage R2 API Tokens → Create API Token**:
   - Permissions: **Object Read & Write** scoped specifically to bucket `radilens-private`.
   - Copy **Access Key ID**, **Secret Access Key**, **Account ID**, and **S3 Endpoint URL** (`https://<ACCOUNT_ID>.r2.cloudflarestorage.com`).

## 2. Backend Environment Configuration (`.env`)

Never put R2 credentials in `frontend-next/.env.local`. Add them only to `.env`:

```env
RADILENS_STORAGE_PROVIDER=r2
R2_ACCOUNT_ID=<YOUR_CLOUDFLARE_ACCOUNT_ID>
R2_ACCESS_KEY_ID=<YOUR_R2_ACCESS_KEY_ID>
R2_SECRET_ACCESS_KEY=<YOUR_R2_SECRET_ACCESS_KEY>
R2_BUCKET_NAME=radilens-private
R2_ENDPOINT_URL=https://<YOUR_CLOUDFLARE_ACCOUNT_ID>.r2.cloudflarestorage.com
```

## 3. Quotas & Limitations

- Default application limits: **8 GB** global budget (`RADILENS_GLOBAL_STORAGE_BUDGET_BYTES`) and **250 MB** per-user budget (`RADILENS_PER_USER_STORAGE_BUDGET_BYTES`), plus a **100 MB** research export cap (`RADILENS_MAX_EXPORT_BYTES`).
- **Important**: Application-level quotas reduce billing risk within Cloudflare R2's free allowance, but **do not guarantee a provider-level spending cap**.
- **Account deletion**: Direct client deletion of `user_profiles` is disabled (`202612070002_phase42_r2_and_profile_safety.sql`) so users cannot indirectly cascade-delete trusted audit/research records. Full account deletion requires an authorized server-side lifecycle in a later phase.
