# Aesthetix Coach (DesignMentor AI)

**Course:** `25CS2207E – Generative AI and AI Platform Engineering`  
**Problem Statement:** #47 — Visual Design Critique Coach  
**Current Phase:** Phase 1 — Project Foundation, Planning & GitHub Setup (Review-1)

## Problem Statement #47 Summary

Design learners, junior UI/UX designers, and student teams often lack timely, rubric-grounded feedback on visual artifacts (posters, slides, UI screens, and wireframes). **Aesthetix Coach (DesignMentor AI)** is a modular AI critique platform that combines multimodal visual analysis, custom-built Transformer models, retrieval-augmented design knowledge, and offline fine-tuned critique generation to deliver structured, actionable feedback with concrete improvement examples.

## System Architecture

```mermaid
flowchart LR
    UI["React Frontend (frontend/)"] --> GW["FastAPI Gateway (gateway/)"]

    GW --> AUTH["Auth Service + MongoDB (services/auth/)"]
    GW --> M1["Module 1: Multimodal AI Critique (services/module1/)"]
    GW --> M2["Module 2: 3 Custom PyTorch Transformers (services/module2/)"]
    GW --> M3["Module 3: RAG / ChromaDB Knowledge Base (services/module3/)"]
    GW --> M4["Module 4: Offline Fine-tuned LLM (services/module4/)"]

    M1 --> IMG["Image Worker (services/image_worker/)"]
    M2 --> ENC["Encoder (classifier / scorer)"]
    M2 --> DEC["Decoder (critique generator)"]
    M2 --> S2S["Seq2Seq (suggestion rewriter)"]
    M3 --> VDB["ChromaDB Vector Store"]
```

## Repository Structure

```text
aesthetix-coach/
├── frontend/                  # React web client (planned)
├── gateway/                   # FastAPI API gateway (planned)
├── services/
│   ├── auth/                  # Auth & RBAC service (MongoDB + JWT)
│   ├── module1/               # Multimodal AI critique service
│   ├── module2/               # 3 custom PyTorch Transformer subpackages
│   │   ├── encoder/
│   │   ├── decoder/
│   │   ├── seq2seq/
│   │   ├── data/
│   │   └── training/
│   ├── module3/               # RAG pipeline with ChromaDB
│   ├── module4/               # Offline fine-tuned LLM service
│   └── image_worker/          # Background image preprocessing worker
├── shared/
│   ├── schemas/               # Strict Pydantic v2 contracts (common.py)
│   ├── auth/                  # Shared JWT / RBAC helpers (planned)
│   └── config/                # Shared settings loader (planned)
├── data/
│   ├── raw/                   # Raw datasets (git-ignored except .gitkeep)
│   ├── processed/             # Cleaned / tokenized datasets
│   └── evaluation/            # Held-out benchmark & evaluation sets
├── models/                    # Local model artifacts (weights git-ignored)
├── infra/
│   ├── docker/                # Dockerfiles (later phases)
│   └── compose/               # Docker Compose stacks (later phases)
├── docs/                      # Architecture & project plan documentation
├── tests/                     # Automated pytest test suites
├── .env.example               # Placeholder environment variables
├── .gitignore                 # Ignore rules for caches, secrets, weights
└── requirements.txt           # Lightweight Phase 1–2 dependencies
```

## Review-1 Rubric Alignment

| Rubric Area | Scope in Aesthetix Coach | Status | Phase Deliverable |
| --- | --- | --- | --- |
| **Module 1 – Existing AI (Text)** | Text-based visual design critique (`POST /m1/text`, `GET /health`) with provider-agnostic adapter, 1-step JSON repair & trace headers | ✅ Complete (Tested) | `services/module1/{adapter,main}.py`, `shared/config/settings.py`, `docs/module1_technical_note.md`, `data/evaluation/module1_text_examples.json`, `tests/test_module1_text.py` |
| **Module 1 (Multimodal AI)** | Image/audio/video artifact critique + background image worker | Planned | `services/image_worker/`, multimodal endpoints in later phases |
| **Module 2 (Custom Transformers)** | Three custom PyTorch Transformers from scratch (`encoder`, `decoder`, `seq2seq`) with leakage-safe split, sampling comparison & ROUGE-L | ✅ Complete (Tested) | `services/module2/`, `docs/module2_architecture.md`, `data/evaluation/module2_results.json`, `tests/test_module2.py` |
| **Module 3 (RAG / Knowledge Base)** | Retrieval-augmented critique grounded in design principles stored in ChromaDB | Planned | `services/module3/`, vector-store env placeholders in `.env.example`, RAG API catalogue in `docs/project_plan.md` |
| **Testing** | Reproducible automated validation from day one | ✅ Active | `tests/test_setup.py` + `tests/test_module1_text.py` verified via `pytest` |
| **GitHub Progress & Coordination** | Clean repo hygiene, role split, branch conventions, and zero committed secrets | ✅ Active | `.gitignore`, `.env.example`, `README.md`, `docs/project_plan.md`, feature branch workflow |

> **Note:** Phase 1 deliberately keeps dependencies lightweight (no PyTorch, ChromaDB, or Docker containers yet) to stay within local 8 GB RAM / CPU-only hardware constraints.

## 3-Member Team Split & Git Branch Convention

| Member | Primary Ownership | Feature Branches |
| --- | --- | --- |
| **Member 1** | Platform Gateway, Auth/RBAC, React Frontend, Integration & Testing | `feat/frontend-*`, `feat/gateway-*`, `feat/auth-*` |
| **Member 2** | Module 1 (Multimodal Critique + Image Worker) & Module 2 (Custom Transformers: Encoder, Decoder, Seq2Seq) | `feat/module1-*`, `feat/module2-*` |
| **Member 3** | Module 3 (RAG / ChromaDB Knowledge Base), Module 4 (Offline Fine-tuned LLM) & Evaluation | `feat/module3-*`, `feat/module4-*` |

### Branching Rules
- Protect `main` — all changes land through Pull Requests with at least one peer review.
- Name branches using the convention:
  - `feat/frontend-<short-desc>`
  - `feat/module1-<short-desc>`
  - `feat/module2-<short-desc>`
  - `feat/module3-<short-desc>`
  - `docs/<short-desc>`, `fix/<short-desc>`, `test/<short-desc>`
- Never commit `.env`, API keys, raw datasets, or model weights (`*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.safetensors`).

## Local Setup (WSL2 Ubuntu)

Designed for **Windows 11 + WSL2 Ubuntu (8 GB RAM, CPU-only)**.

```bash
# 1. Navigate to the repository in WSL2
cd /mnt/c/aesthetix-coach

# 2. Ensure Python venv tooling is available and create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip and install lightweight Phase 1–2 dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Copy environment template (keep LLM_PROVIDER=mock for local CPU dev)
cp .env.example .env

# 5. Run baseline smoke tests
python -m pytest -v
```

### Quick Windows PowerShell Verification

```powershell
cd C:\aesthetix-coach
python -m pytest -v
```

## Documentation

- Detailed engineering roadmap, hardware plan, API catalogue, error codes, and team matrix: [`docs/project_plan.md`](docs/project_plan.md)
