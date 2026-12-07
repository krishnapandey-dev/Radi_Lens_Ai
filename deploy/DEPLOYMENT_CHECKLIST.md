# RadiLens Phase 7: Oracle Cloud + Cloudflare Pages Deployment Checklist

All infrastructure uses **zero-cost tiers** (Oracle Cloud Always Free Ampere A1 ARM64, Cloudflare Pages, existing Supabase & private Cloudflare R2).

## Consolidated Manual Checklist (Oracle Cloud, Cloudflare & Supabase)

1. **Oracle Cloud Infrastructure (OCI)**:
   - Provision one Always Free **VM.Standard.A1.Flex** (Ubuntu 24.04 ARM64, 2–4 OCPUs, 12–24 GB RAM).
   - Open VCN Security List ingress ONLY for TCP ports **22** (SSH, restricted to your IP), **80** (ACME HTTP-01), and **443** (HTTPS). Keep port **8000** closed publicly.
   - Note the VM public IP and SSH key, then provide SSH access or run the VM setup commands below.

2. **Cloudflare Pages (`frontend-next`)**:
   - Connect GitHub repository `krishnapandey-dev/Radi_Lens_Ai`, branch `main`.
   - **Root directory**: `frontend-next`
   - **Build command**: `npm run build`
   - **Output directory**: `dist`
   - **Environment Variables** (public only — never add R2 or DB secrets):
     - `VITE_API_BASE_URL=https://<YOUR_API_HOSTNAME>` (e.g. `https://<VM_IP>.sslip.io` or custom domain)
     - `VITE_SUPABASE_URL=<YOUR_SUPABASE_URL>`
     - `VITE_SUPABASE_PUBLISHABLE_KEY=<YOUR_SUPABASE_ANON_OR_PUBLISHABLE_KEY>`

3. **Supabase Dashboard (Authentication & Email)**:
   - **URL Configuration**: Set **Site URL** to `https://<YOUR_PAGES_DOMAIN>` and add `https://<YOUR_PAGES_DOMAIN>/**` to **Redirect URLs**.
   - **Email Delivery**: Configure SMTP or verify confirmation/recovery emails work before enabling open registration; keep access restricted to designated demonstration accounts until verified.

4. **Cutover Discipline**:
   - Stop the local FastAPI backend (`127.0.0.1:8000`) before starting the cloud backend so local and cloud workers never poll the same database simultaneously.

---

## VM Setup Commands (Run Once on Oracle ARM64 VM)

```bash
sudo apt-get update && sudo apt-get install -y python3.11 python3.11-venv git rsync caddy ufw
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp && sudo ufw --force enable

sudo mkdir -p /opt/radilens && sudo chown -R ubuntu:ubuntu /opt/radilens
git clone https://github.com/krishnapandey-dev/Radi_Lens_Ai.git /opt/radilens/app
cd /opt/radilens/app

python3.11 -m venv /opt/radilens/venv
/opt/radilens/venv/bin/pip install --upgrade pip
/opt/radilens/venv/bin/pip install -r deploy/requirements-arm64.txt

# Copy and fill production environment (chmod 600)
cp deploy/.env.production.example /opt/radilens/.env
chmod 600 /opt/radilens/.env
```

Transfer checkpoints from MacBook:
```bash
chmod +x deploy/sync_models_to_oracle.sh
./deploy/sync_models_to_oracle.sh ubuntu@<ORACLE_VM_IP> ~/.ssh/<key>
```

Enable systemd & Caddy HTTPS:
```bash
sudo cp deploy/radilens-api.service /etc/systemd/system/radilens-api.service
sudo systemctl daemon-reload && sudo systemctl enable --now radilens-api

# Update Caddyfile with <VM_IP>.sslip.io or your custom domain:
sudo cp deploy/Caddyfile.example /etc/caddy/Caddyfile
sudo systemctl reload caddy
```
