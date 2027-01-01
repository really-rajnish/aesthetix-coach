# Project Plan — Aesthetix Coach (DesignMentor AI)

**Course:** `25CS2207E – Generative AI and AI Platform Engineering`  
**Problem Statement:** #47 — Visual Design Critique Coach  
**Phase Covered by This Commit:** Phase 1 (Foundation, Planning, and GitHub Setup)

---

## 1. Problem Statement & Objectives

Visual design critique requires combining **perceptual judgment** (layout balance, color contrast, typographic hierarchy, whitespace, alignment) with **pedagogical clarity** (explaining *why* something works or fails and *how* to fix it with concrete examples). Students and junior designers frequently lack immediate, consistent, rubric-based feedback during iteration.

**Aesthetix Coach (DesignMentor AI)** addresses this by providing:
1. Structured, rubric-aligned critiques of visual design questions and uploaded artifacts.
2. Three purpose-built PyTorch Transformer architectures (Encoder, Decoder, Seq2Seq) trained on curated design-critique tasks.
3. Grounded recommendations retrieved from curated design theory and heuristics via RAG (ChromaDB).
4. An offline fine-tuned critique model path (Module 4) for reproducible, low-cost inference in later phases.

---

## 2. Core User Roles

| Role | Primary Capabilities | Access Scope |
| --- | --- | --- |
| **Student** | Submit design questions and image artifacts, view structured critiques and revision examples, browse personal critique history | Own submissions, public design guidelines |
| **Mentor** | All Student capabilities plus reviewing student submissions, annotating critiques, and flagging model hallucinations or weak suggestions | Assigned cohorts, review dashboards |
| **Admin** | Manage users/roles, curate RAG knowledge-base documents, monitor service health, error rates, and evaluation benchmarks | Full platform administration |

---

## 3. Scope Boundaries

### In Scope (Course Project)
- Text- and image-based visual design critique workflows across Modules 1–4.
- Shared strict Pydantic v2 API contracts and standardized JSON error envelopes.
- JWT-based authentication with role-based access control (Student, Mentor, Admin).
- Reproducible automated tests (`pytest`) for contracts, services, and end-to-end smoke checks.
- Containerized deployment manifests (`infra/docker/`, `infra/compose/`) in later phases.

### Out of Scope (Non-Goals)
- Real-time collaborative canvas editing (e.g., building a Figma clone).
- Full browser-based GPU training on local student laptops.
- Commercial payment, billing, or third-party enterprise SSO integrations.
- Automated copyright/trademark legal clearance for uploaded designs.

---

## 4. Hardware-Aware Engineering Plan (8 GB RAM / CPU-Only Local Dev)

Local development runs on **Windows 11 + WSL2 Ubuntu** with **8 GB RAM** and **Intel integrated graphics (no local CUDA GPU)**. Every engineering decision accounts for this constraint:

| Constraint | Engineering Strategy |
| --- | --- |
| **8 GB RAM ceiling** | Keep local Python environment lean (`requirements.txt` contains only FastAPI, Uvicorn, Pydantic, python-dotenv, httpx, and pytest during Phases 1–2). Avoid running Docker Desktop, MongoDB, ChromaDB, and ML frameworks simultaneously on a single laptop unless budgeted. |
| **CPU-only local dev** | Use `LLM_PROVIDER=mock` in `.env` during unit/integration tests and gateway development so API flows run instantaneously with zero API cost and minimal memory. |
| **PyTorch Transformer training (Module 2)** | Build and unit-test tiny CPU-friendly model shapes locally; run full training epochs on cloud GPUs (e.g., Google Colab / Kaggle) and store checkpoints outside Git (`.gitignore` excludes `*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.safetensors`). |
| **ChromaDB / Embeddings (Module 3)** | Defer ChromaDB installation and vector indexing until Phase 3; keep `data/raw/` and `chroma_db/` git-ignored. |
| **Containerization** | Defer Dockerfiles and Compose configs (`infra/docker/`, `infra/compose/`) until Phase 4 integration so Phase 1 stays fast and clean. |

---

## 5. API Catalogue Summary (Modules 1–3)

All APIs are exposed behind the FastAPI Gateway (`gateway/`) with shared Pydantic v2 schemas (`shared/schemas/common.py`) and consistent JSON envelopes.

| Module | Method & Path (Planned) | Purpose | Primary Request / Response Contract |
| --- | --- | --- | --- |
| **Auth** | `POST /api/v1/auth/register` | Register a new Student account | Email, password, display name -> user summary |
| **Auth** | `POST /api/v1/auth/login` | Issue access & refresh JWT tokens | Credentials -> token pair (`15m` access / `7d` refresh) |
| **Auth** | `POST /api/v1/auth/refresh` | Rotate access token | Refresh token -> new access token |
| **Module 1** | `POST /api/v1/module1/critique-text` | Structured design Q&A critique | `TextRequest` -> `TextResponse` |
| **Module 1** | `POST /api/v1/module1/critique-image` | Multimodal critique of uploaded visual artifact | Multipart image + optional prompt -> rubric scores, critique, concrete edits |
| **Module 2** | `POST /api/v1/module2/encoder/classify` | Classify design issue category / severity | `TextRequest` -> predicted label & confidence scores |
| **Module 2** | `POST /api/v1/module2/decoder/generate` | Generate critique explanation from custom Decoder | `TextRequest` -> `TextResponse` |
| **Module 2** | `POST /api/v1/module2/seq2seq/rewrite` | Rewrite vague feedback into actionable critique | `TextRequest` -> `TextResponse` |
| **Module 3** | `POST /api/v1/module3/rag/query` | Retrieve design heuristics and synthesize grounded critique | `TextRequest` -> `TextResponse` + source citations |
| **Module 3** | `POST /api/v1/module3/rag/ingest` | Admin-only ingestion of design guideline documents | Document payload -> indexed chunk count |

---

## 6. Standardized JSON Error Codes

Every non-2xx error response follows `ErrorResponse` from `shared/schemas/common.py`:

```json
{
  "success": false,
  "error": {
    "code": "INVALID_INPUT",
    "message": "question must contain at least 5 characters."
  },
  "request_id": "req_01j..."
}
```

| Error Code | HTTP Status | When Returned |
| --- | --- | --- |
| `INVALID_INPUT` | `400` / `422` | Payload fails Pydantic v2 validation, missing fields, unsupported file type, or oversized upload (`> MAX_UPLOAD_MB`) |
| `UNAUTHENTICATED` | `401` | Missing, expired, or invalid JWT access token |
| `FORBIDDEN` | `403` | Authenticated user lacks the required role (e.g., Student calling an Admin ingestion endpoint) |
| `MODEL_TIMEOUT` | `504` | Upstream LLM API, local Transformer inference, or worker exceeded timeout budget |
| `MODEL_OUTPUT_INVALID` | `502` | Model returned malformed output that failed strict schema validation |

---

## 7. 4-Month Milestone Roadmap

| Timeline | Phase | Key Deliverables |
| --- | --- | --- |
| **Month 1** | **Phase 1: Foundation & Review-1** | Repo structure, `.gitignore`, `.env.example`, lightweight `requirements.txt`, `shared/schemas/common.py`, `README.md`, `docs/project_plan.md`, baseline `pytest` smoke tests, GitHub setup & branch rules |
| **Month 2** | **Phase 2: Gateway, Auth & Module 1** | FastAPI Gateway with standardized error handling, JWT/MongoDB auth + RBAC, Module 1 mock & live multimodal critique endpoints, image preprocessing worker, React frontend skeleton |
| **Month 3** | **Phase 3: Module 2 & Module 3** | Custom PyTorch Encoder, Decoder, and Seq2Seq Transformers (cloud-GPU trained, CPU-evaluated), ChromaDB RAG ingestion & citation-grounded querying, evaluation datasets in `data/evaluation/` |
| **Month 4** | **Phase 4: Module 4, Integration & Release** | Offline fine-tuned LLM integration (Module 4), Docker/Compose packaging under `infra/`, full regression & latency benchmarking, final demo and presentation |

---

## 8. 3-Member Responsibility Matrix

| Workstream | Member 1 (Platform & UI) | Member 2 (Modules 1 & 2) | Member 3 (Modules 3 & 4) |
| --- | --- | --- | --- |
| Repo setup, CI hygiene, PR reviews | **Lead** | Contributor | Contributor |
| Shared schemas (`shared/schemas/`) & error handling | **Lead** | Reviewer | Reviewer |
| React Frontend (`frontend/`) | **Lead** | Contributor | — |
| FastAPI Gateway & Auth (`gateway/`, `services/auth/`) | **Lead** | — | Reviewer |
| Module 1 Multimodal AI & Image Worker | Reviewer | **Lead** | — |
| Module 2 Custom Transformers (Encoder/Decoder/Seq2Seq) | — | **Lead** | Contributor |
| Module 3 RAG / ChromaDB Knowledge Base | Reviewer | — | **Lead** |
| Module 4 Offline Fine-tuned LLM | — | Contributor | **Lead** |
| Automated Testing & Evaluation Benchmarks | **Lead** (unit/API) | Module 1–2 tests | Module 3–4 evals |
| Docker / Compose Packaging (Phase 4) | **Lead** | Contributor | Contributor |
