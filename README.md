# Ad Intel — Architecture, Mathematical Engine & Peer-Review Specification (`v2.3`)

> **SECURITY NOTICE (PRIVATE REPOSITORY ONLY)**: This repository contains internal multi-site business modeling, CAPI slot probe specifications, and empirical calibration baselines. **Keep this GitHub repository strictly `Private`** to prevent external crawlers or competitors from correlating standalone store domains or ad operations. `.gitignore` physically blocks `*.sqlite`, `.env`, and raw order exports.

## Repository Structure

- `docs/01_商业模式建模与业务逻辑规范_v2_3.md` — Parameterized three-layer business meta-model, three-basis unit economics (`acct`, `cash`, and 180-day rolling reserve discounted `eff`), `sku_role` diluent isolation, and dynamic `Site Epoch` bridge.
- `docs/02_目标靶点与数学模型终版规范_v2_3.md` — Unified T1–T5 tactical deliverables, 5-stream data contract, and v2.3 6-stage conjugate funnel mathematical specification with verified real-case audits.
- `docs/03_技术栈与工程架构评审规范_v2_3.md` — Production Linux Docker Compose stack (`FastAPI + PostgreSQL 16 + Procrastinate + MinIO + Qdrant + DINOv3 + Gemini`), 4 hard engineering contracts (daily `UTC-8` deterministic batch, 10m synthetic cashier/CAPI probes, append-only triggers & bit-for-bit `PCG64` replay, visitor-deduped funnel primary key), and 4-step legacy SQLite migration plan.
- `docs/04_Claude评审实库交叉核验与终版裁决规范_v2_3.md` — Full forensic audit reconciling Claude's v2.2 mathematical review against the live `ad_brain_v3_snapshot_20261217.sqlite` production snapshot (proof and fix of the zero-order checkout monotonicity inversion paradox, hosted-cashier non-terminal session denominator, prior-pool sanitization, and 5 peptide operational adaptations).
- `docs/archive_claude_review_v2_2/` — Unmodified archive of Claude's v2.2 mathematical review, rewritten Chapter 3, and simulation calibration appendix for full audit traceability.
- `engine/ch3_ref_v2_3.py` — Zero-dependency (`numpy` + stdlib) production reference engine implementing all v2.3 patches while preserving 100% bit-for-bit backward compatibility via `legacy_v2_2_params()`.
- `engine/verify_ci.py` — Deterministic CI regression test suite verifying all 33 legacy v2.2 vectors and v2.3 monotonicity/patch vectors bit-for-bit.
- `engine/calibration_baseline_20261217.json` — Aggregate-only (zero PII, zero domain names) empirical calibration baseline from the Dec 2026 snapshot.

## Quick Verification

```bash
python3 engine/verify_ci.py
```
