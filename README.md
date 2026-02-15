# ALMA — Collaborative Learning with LLM (Streamlit + LangGraph + HF Router + RAG)

ALMA is a learning coach that guides users through **missions** (structured learning paths) using a **multi-agent LangGraph pipeline**. It supports a **two-channel chat** and an optional **RAG** layer (Sentence Transformers + FAISS) for knowledge-grounded assistance.

---

## Table of Contents
- [Features](#features)
- [Quick Start](#quick-start)
- [Create a Hugging Face Token](#create-a-hugging-face-token)
- [Environment Variables](#environment-variables)
- [Run the App](#run-the-app)
- [Architecture Overview](#architecture-overview)
- [Two Parallel Processes](#two-parallel-processes)
- [Mission Flow (Step by Step)](#mission-flow-step-by-step)
- [Project Structure](#project-structure)
- [Agents (Roles)](#agents-roles)
- [Agents (What each agent does)](#agents-what-each-agent-does)
- [Mission System (YAML)](#mission-system-yaml)
- [RAG System](#rag-system)
- [Debugging & Logs](#debugging--logs)
- [Sharing the Project (Git + Secrets)](#sharing-the-project-git--secrets)

---

## Features
- Streamlit UI with a guided **6-step mission flow** (Pick → Brief → V1 → Coach → V2 → Compare)
- LangGraph **multi-agent orchestration** (Router, Decider, Builder, Critic, Gatekeeper, Progress Evaluator, Suggester)
- Two chat channels:
  - `coach`: general coaching + commands
  - `v1_help`: help for the current mission question (context-aware)
- Optional RAG (SentenceTransformers + FAISS) for grounded hints and rewrites
- Strict JSON validation for agent outputs + robust fallback mechanisms
- Logs per run stored in `logs/`

---

## Quick Start

### 1) Clone and create a virtualenv
```bash
git clone https://github.com/maleksefi-hub/alma_task.git
cd alma_task

python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows
2) Install dependencies
pip install -r requirements.txt
3) Configure environment variables
cp .env.example .env
Then edit .env (see below).

4) Run
streamlit run streamlit_app.py
Create a Hugging Face Token
You need a Hugging Face token to call the model through HF Router.

Sign in to Hugging Face

Open Settings (profile menu, top-right)

Go to Access Tokens

Click New token / Create new token

Fill in:

Name: alma-streamlit

Role/Scope: Read (sufficient for API calls)

Click Create and copy the token immediately
⚠️ You may not be able to see it again.

Environment Variables
Recommended: put secrets in .env (never in code).

Example .env:

HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct:novita
HF_BASE_URL=https://router.huggingface.co/v1
HF_MAX_TOKENS=900

# Optional
ALMA_TEMPERATURE=0.2
If you prefer one-line execution (local only), this works too:

HF_TOKEN="hf_..." \
HF_MODEL="meta-llama/Llama-3.1-8B-Instruct:novita" \
HF_BASE_URL="https://router.huggingface.co/v1" \
HF_MAX_TOKENS="900" \
streamlit run streamlit_app.py
✅ Never commit tokens in scripts, READMEs, or logs.

Run the App
streamlit run streamlit_app.py
Then open the URL Streamlit prints (usually http://localhost:8501).

Architecture Overview
The application has three layers:

Layer 1 — UI (Streamlit)
Navigation between steps

Question display + answer submission

Feedback visualization

Two chat tabs (coach, v1_help)

Export/debug panels

Layer 2 — Conversation Engine (LangGraph)
A state graph orchestrating a multi-agent pipeline

Central shared state: CoachState (Pydantic)

Agents are graph nodes (Builder, Critic, etc.)

Layer 3 — External Services
LLM client: Hugging Face Router (OpenAI-compatible API)

RAG: SentenceTransformers + FAISS

Mission system: YAML library (app/missions/library.yaml)

Two Parallel Processes
Process A — Standalone Chatbot
Always available:

coach channel: free conversation, suggestions, commands

v1_help channel: contextual help during a mission

Uses the same agent pipeline and can run even without a mission.

Process B — Mission-Guided Learning Path
Structured learning flow tightly coupled with mission YAML:

Mission selection

Brief consultation

V1 answering (question-by-question)

V1 compilation

V2 writing

V1 vs V2 comparison

How they connect: the chatbot stays available during missions and receives mission context when active.

Mission Flow (Step by Step)
Pick a mission

Read the brief (story, objective, constraints, questions)

Answer V1 questions sequentially

each submission triggers agent evaluation + feedback

Compile V1

Coach phase (Gatekeeper checks readiness)

Write V2 (improved version)

Compare V1 vs V2 (progress report + next steps)

Project Structure
alma_crispdm_coach/
├── app/
│   ├── agents/
│   │   ├── builder.py
│   │   ├── critic.py
│   │   ├── decider.py
│   │   ├── gatekeeper.py
│   │   ├── graph.py
│   │   ├── intent.py
│   │   ├── progress_eval.py
│   │   ├── rewrite_with_rag.py
│   │   ├── router.py
│   │   └── suggester.py
│   ├── llm/
│   │   ├── client.py
│   │   └── text.py
│   ├── missions/
│   │   ├── loader.py
│   │   └── library.yaml
│   ├── rag/
│   │   ├── build_index.py
│   │   └── retriever.py
│   └── state.py
├── logs/
├── .streamlit/
│   └── config.toml
├── .env.example
├── requirements.txt
├── streamlit_app.py
└── README.md
Agents (Roles)
Intent: detects user intent (heuristics + LLM fallback)

Router: chooses which agent should respond next

Decider: evaluates answer quality (0–3) → routes to Builder/Critic/Approve

Builder: Socratic guidance (never gives full solution)

Critic: challenges answer to drive improvements

Gatekeeper: validates compiled V1 before moving to V2

Progress Evaluator: compares V1 vs V2 and reports learning progress

Suggester: provides 3 actionable options when the user is stuck

Rewrite with RAG: enriches guidance using retrieved chunks

Agents (What each agent does)
The LangGraph engine orchestrates a set of specialized agents. Each agent reads/writes the shared CoachState and returns structured outputs (often JSON) used for routing, feedback, and UI rendering.

Intent (intent detection)
Goal: detect what the user is trying to do (definition / compare / help / answer / normal)

How: fast heuristics first (regex + keywords), LLM fallback when ambiguous

Output: normalized intent + optional parameters stored in state

Router (conversation routing)
Goal: choose which agent should respond next

How: deterministic rules first; if unclear, ask the LLM to select a route

Output: _next_node + routing metadata

Decider (answer quality evaluator)
Goal: score a student answer and decide what happens next

How: rubric-based evaluation (relevance, correctness, specificity, testability)

Output: approve / builder / critic + short justification

Builder (Socratic guidance)
Goal: help the user improve without giving the full solution

Behavior: asks reflective questions with hints

Special mode: if the user is “stuck” (e.g., “idk/jsp”), can switch to simple multiple-choice

Output: JSON including question_type, focus, question, optional choices, and why

Critic (challenge + improvement driver)
Goal: challenge partially-correct answers to push the user toward a stronger version

Behavior: identifies weak points, proposes what a better answer must include, and asks a revision question

Output: structured feedback (often includes an exact quote + critique + expected improvements)

Gatekeeper (V1 quality gate)
Goal: decide if the compiled V1 is good enough to enter the “Coach → V2” phase

How: generic checks (structure, minimum length, constraints, evaluation criteria) + mission-specific rubric from YAML

Output: PASS/NOT READY + checklist of checks + next step suggestion

Progress Evaluator (V1 vs V2 comparison)
Goal: measure learning progress between V1 and V2

How: compares coverage and structure (and optionally mission learning objectives)

Output: verdict + strengths + gaps + next action + a reflective question

Suggester (3 concrete options)
Goal: when the user is stuck, propose exactly 3 actionable next moves

Output: three short suggestions + one-line justification each

Rewrite with RAG (optional enrichment)
Goal: enrich a suggestion/answer using retrieved knowledge snippets

How: retrieves top-k chunks from FAISS and reformulates guidance using that context

Output: structured enriched fields (definition, minimal test, pitfalls, project-specific reformulation)

Mission System (YAML)
Missions are defined in app/missions/library.yaml.

Typical structure:

- id: ai_cls_001
  title: "Classification vs Regression"
  level: "very_beginner"
  domain: "ai"
  story: "..."
  problematic:
    prompt: "..."
    questions:
      - id: q1
        q: "..."
      - id: q2
        q: "..."
    rubric:
      must_include: ["..."]
      common_mistakes: ["..."]
    learning_objectives: ["..."]
  data: []
  constraints: []
Used by:

UI (to display missions/questions)

Gatekeeper (rubric checks)

Progress evaluator (learning objectives)

RAG System
Build index
app/rag/build_index.py creates:

meta.json

chunks.jsonl

FAISS index files

Retrieve
app/rag/retriever.py:

encodes queries with SentenceTransformers

searches FAISS (or cosine fallback)

returns structured chunks

RAG is used in nodes like:

definitions, comparisons, “help” messages

on-demand “RAG rewrite” of suggestions

Caching:

model cache

file mtime-based cache for meta/chunks/index

