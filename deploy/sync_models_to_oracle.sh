#!/usr/bin/env bash
# Securely transfer existing RadiLens checkpoints and TorchXRayVision weights
# from local MacBook to Oracle Cloud ARM64 VM without retraining or downloading.
#
# Usage:
#   ./deploy/sync_models_to_oracle.sh ubuntu@<ORACLE_VM_IP> [path_to_ssh_key]

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <user@oracle_vm_ip> [ssh_key_path]"
  exit 1
fi

TARGET="$1"
SSH_KEY_FLAG=""
if [ $# -ge 2 ]; then
  SSH_KEY_FLAG="-i $2"
fi

echo "==> Verifying local model checksums before transfer..."
source .venv/bin/activate
python scripts/verify_models.py

echo "==> Creating target directories on $TARGET..."
ssh $SSH_KEY_FLAG "$TARGET" "mkdir -p /opt/radilens/app/models ~/.torchxrayvision/models_data"

echo "==> Syncing classifier checkpoints (models/*.pth)..."
rsync -avz --progress -e "ssh $SSH_KEY_FLAG" models/*.pth "$TARGET:/opt/radilens/app/models/"

if [ -d "$HOME/.torchxrayvision/models_data" ]; then
  echo "==> Syncing TorchXRayVision verifier & PSPNet weights..."
  rsync -avz --progress -e "ssh $SSH_KEY_FLAG" "$HOME/.torchxrayvision/models_data/" "$TARGET:~/.torchxrayvision/models_data/"
fi

echo "==> Verifying remote model checksums..."
ssh $SSH_KEY_FLAG "$TARGET" "cd /opt/radilens/app && /opt/radilens/venv/bin/python scripts/verify_models.py"
echo "==> Model transfer and verification complete."
