# RadiLens V2 — Project Context

## Overview

RadiLens V2 is a modular, CPU-first, research-stage clinical decision-support inference engine for automated pneumonia detection and radiographic explainability from chest X-ray images. It is **not** an autonomous clinical diagnostic device.

## Repository & Phase 1 Scope

- **Repository**: `https://github.com/krishnapandey-dev/Radi_Lens_Ai` (`v1-backup` preserves the legacy Phase 0 / V1 application).
- **Phase 1 Scope**: Pure Python ML inference engine (`backend/`), verification/benchmarking scripts (`scripts/`), automated test suite (`tests/`), and technical documentation (`docs/`).
- **Explicit Exclusions in Phase 1**:
  - Frontend files (`frontend/index.html`, `frontend/patient-records.html`, `frontend/analytics.html`) remain untouched.
  - Original model checkpoints in `models/` are read-only and never retrained or modified.
  - FastAPI HTTP routes, authentication, database persistence, patient records, and cloud deployment belong to later phases.

## Hardware & Target Environments

- **Development Environment**: Apple MacBook Air (Apple M1, ARM64, 8 logical cores, 8 GiB RAM, macOS 26.7.1, Python 3.11.15).
- **Deployment Target**: CPU-based Linux cloud servers (potentially Oracle Cloud ARM64; Linux ARM64 compatibility is not claimed until directly verified in that target environment).
