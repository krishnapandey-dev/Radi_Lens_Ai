"""Trusted local operator CLI to review uploaded images bound to exact SHA-256 digests."""

from __future__ import annotations

import argparse
import os
import sys

import httpx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Approve or reject a RadiLens uploaded image bound to its SHA-256 digest."
    )
    parser.add_argument("--upload-id", required=True, help="Server-generated upload identifier.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true", help="Approve upload for research inference.")
    group.add_argument("--reject", action="store_true", help="Reject upload.")
    parser.add_argument("--note", default=None, help="Optional operator review note.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Local FastAPI server base URL (default: http://127.0.0.1:8000).",
    )
    args = parser.parse_args(argv)

    token = os.getenv("RADILENS_OPERATOR_TOKEN")
    if not token:
        print("ERROR: RADILENS_OPERATOR_TOKEN environment variable is required.", file=sys.stderr)
        return 2

    headers = {"Authorization": f"Bearer {token}"}
    base = args.base_url.rstrip("/")

    with httpx.Client(timeout=10.0) as client:
        meta_resp = client.get(f"{base}/api/v1/uploads/{args.upload_id}", headers=headers)
        if meta_resp.status_code != 200:
            print(f"ERROR fetching upload metadata ({meta_resp.status_code}): {meta_resp.text}", file=sys.stderr)
            return 1

        upload_meta = meta_resp.json()
        digest = upload_meta["sha256"]
        decision = "approved" if args.approve else "rejected"
        review_resp = client.post(
            f"{base}/api/v1/operator/uploads/{args.upload_id}/review",
            headers=headers,
            json={
                "decision": decision,
                "expected_sha256": digest,
                "note": args.note,
            },
        )
        if review_resp.status_code != 200:
            print(f"ERROR recording review ({review_resp.status_code}): {review_resp.text}", file=sys.stderr)
            return 1

        print(f"{decision.upper()} {args.upload_id} (sha256={digest})")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
