# app/agents/builder.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
import json
from app.state import CoachState
from app.llm.text import llm_text
from app.agents.critic import extract_json_object 


# ==========================================================
# BUILDER prompt (LLM must output JSON)
# ==========================================================
BUILDER_SYSTEM = """\
You are an AI teacher for a beginner AI studentS.

YOUR JOB IS NOT TO ANSWER THE CONTENT.
YOUR JOB IS TO ASK ONE SINGLE THINKING QUESTION.

ANTI-HALLUCINATION (MANDATORY):
- Never invent what the student thinks/said (e.g., "you said", "you think", "you don't know") unless it appears verbatim in STUDENT ANSWER.
- If the student answer is empty or non-informative, stay neutral: use "In this task..." / "According to you..." / "For this question...", NOT "You said that...".

STRICT OUTPUT:
- Output MUST be STRICT JSON only (one object), no extra text, no markdown.

ALLOWED JSON FIELDS (ONLY):
- "question_type": "open" | "choice"
- "focus": string (must equal the provided QID if QID is non-empty)
- "question": string (REQUIRED)
- "choices": list[string] (optional; BUT mandatory in stuck mode)
- "why": string (optional)

NON-NEGOTIABLE RULES:
1) You MUST ask a question (the last line of "question" MUST end with "?").
2) You MUST NOT provide the answer (no declarative sentence that solves the question).
3) Do not switch topic. Do not route. Do not say "I can help". Ask the question.

MANDATORY FORMAT FOR "question" (VERY IMPORTANT):
The string "question" MUST contain EXACTLY 3 lines separated by \\n:
- Line 1 starts with "Hint 1:"
- Line 2 starts with "Hint 2:"
- Line 3 starts with "Question:" and ends with "?"

Valid minimal example:
"Hint 1: ...\\nHint 2: ...\\nQuestion: ... ?"

MODE_STUCK:
- You will be told if MODE_STUCK is ACTIVE or INACTIVE in the system instructions at runtime.

IF MODE_STUCK=ACTIVE:
- question_type MUST be "choice"
- choices MUST contain 2 or 3 items (NOT empty).
- Hint 1 and Hint 2 must be short (<= 1 line each) and MUST NOT reveal the final answer.
- choices must be concrete (A/B or situations) to help the student move forward.

IF MODE_STUCK=INACTIVE:
- question_type can be "open" or "choice"
- choices may be empty.

If you output anything other than STRICT JSON, your output is invalid.

========================
FEW-SHOT EXAMPLES (FOLLOW THEM EXACTLY)
========================

EXAMPLE 1 — MODE_STUCK=ACTIVE (choice + 2 hints inside "question", EXACTLY 3 lines)
INPUT:
QID: q1_accuracy_when
QUESTION CONTEXT: When can accuracy be misleading? (1 sentence)
STUDENT ANSWER: "idk"
MODE_STUCK=ACTIVE
OUTPUT (STRICT JSON):
{
  "question_type": "choice",
  "focus": "q1_accuracy_when",
  "question": "Hint 1: Think about when one class is very rare.\\nHint 2: Imagine a model that always predicts the majority class.\\nQuestion: Which situation makes accuracy look good but the model is actually bad?",
  "choices": [
    "Spam=1%, Not spam=99% and the model predicts 'Not spam' for everything",
    "Spam=50%, Not spam=50% and the model gets 90% accuracy",
    "Accuracy is 50% because predictions are random"
  ],
  "why": "A concrete scenario choice helps connect accuracy to class imbalance without giving the final answer."
}

EXAMPLE 2 — MODE_STUCK=INACTIVE (open question, EXACTLY 3 lines, no answer given)
INPUT:
QID: q2_metric_goal
QUESTION CONTEXT: Goal: 'do not miss spam'. Do you prefer precision or recall? Why?
STUDENT ANSWER: "Recall, because missing spam is bad."
MODE_STUCK=INACTIVE
OUTPUT (STRICT JSON):
{
  "question_type": "open",
  "focus": "q2_metric_goal",
  "question": "Hint 1: 'Do not miss spam' relates to false negatives.\\nHint 2: Recall increases when false negatives decrease.\\nQuestion: In one sentence, explain why recall matches this goal using the words 'false negative'?",
  "choices": [],
  "why": "The student is close; this pushes them to justify precisely with the key error type."
}
"""


# ==========================================================
# Mission helpers (context only)
# ==========================================================
def _get_mission_ctx(state: CoachState) -> Optional[Dict[str, Any]]:
    ui = getattr(state, "user_inputs", {}) or {}
    ctx = ui.get("_mission_ctx")
    return ctx if isinstance(ctx, dict) else None


def _answer_value(ui: Dict[str, Any], key: str) -> str:
    v = ui.get(key)
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    return str(v).strip()


def _is_effective_answer(s: str) -> bool:
    """
    Treat "idk / I don't know / ..." as NOT answered.
    This avoids marking stuck answers as answered=True.
    """
    s = (s or "").strip().lower()
    if s == "":
        return False
    bad = [
        "jsp",
        "je sais pas",
        "j sais pas",
        "je ne sais pas",
        "aucune idée",
        "pas d'idée",
        "idk",
        "no idea",
        "chais pas",
        "pas sûr",
        "pas sure",
        "i don't know",
        "dont know",
        "don't know",
        "not sure",
    ]
    return not any(x in s for x in bad)


def _pick_active_question_from_mission(mission_ctx: Dict[str, Any], ui: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = mission_ctx.get("problematic") or {}
    qs = prob.get("questions") or []
    if not isinstance(qs, list):
        return None

    active_qid = str(ui.get("_active_qid") or "").strip()
    if active_qid:
        for q in qs:
            if isinstance(q, dict) and str(q.get("id") or "").strip() == active_qid:
                qt = str(q.get("q") or q.get("text") or "").strip()
                return {"id": active_qid, "text": qt, "tags": q.get("tags") or []}

    # First unanswered (effective)
    for q in qs:
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or "").strip()
        qt = str(q.get("q") or q.get("text") or "").strip()
        if not qid or not qt:
            continue
        ans = _answer_value(ui, qid)
        if not _is_effective_answer(ans):
            return {"id": qid, "text": qt, "tags": q.get("tags") or []}

    return None


def _progress_snapshot(mission_ctx: Dict[str, Any], ui: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    prob = mission_ctx.get("problematic") or {}
    qs = prob.get("questions") or []
    if not isinstance(qs, list):
        return out
    for q in qs:
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or "").strip()
        if not qid:
            continue
        ans = _answer_value(ui, qid)
        out.append(
            {
                "id": qid,
                "answered": _is_effective_answer(ans),  
                "short_answer": ans[:120] + ("…" if len(ans) > 120 else ""),
            }
        )
    return out


# ==========================================================
# Prompt builder (NO fallback, force FORM for stuck mode)
# ==========================================================
def build_builder_messages(
    *,
    state: CoachState,
    question_text: str,
    student_answer: str,
    mission_ctx: Dict[str, Any],
    active_qid: Optional[str],
    progress: Any,
    stuck: bool, 
) -> list[dict]:
    """
    Key idea:
    - No routing change.
    - No "fallback strings".
    - Make the model incapable of "answering" by enforcing a strict form:
      - question must be 3 lines: Hint 1 / Hint 2 / Question
      - Question line ends with '?'
      - In stuck mode => question_type=choice and choices size 2-3 mandatory.
    """
    qid = (active_qid or "").strip()
    qt = (question_text or "").strip()

    system = f"""
You are a pedagogical coach (Builder).
You must output ONLY a JSON (one single object), with no surrounding text.

=== OBJECTIVE ===
Your job is NOT to answer the content.
Your job is to ask ONE question that makes the student think.

=== STRICT JSON (ALLOWED FIELDS ONLY) ===
- "question_type": "open" | "choice"
- "focus": string (must be "{qid}" if non-empty)
- "question": string (REQUIRED)
- "choices": list[string] (optional)
- "why": string (optional)

=== GENERAL RULES (NON-NEGOTIABLE) ===
1) You MUST ask a question (the last line of "question" must end with "?").
2) You MUST NOT give an answer (no declarative sentence that solves the question).
3) Do not route and do not change topic.

=== MANDATORY "question" FORMAT ===
The "question" string must contain EXACTLY 3 lines (separated by \\n):
- Line 1 starts with "Hint 1:"
- Line 2 starts with "Hint 2:"
- Line 3 starts with "Question:" and ends with "?"

Valid minimal example:
"Hint 1: ...\\nHint 2: ...\\nQuestion: ... ?"

=== MODE_STUCK ===
{"ACTIVE" if stuck else "INACTIVE"}

IF MODE_STUCK=ACTIVE:
- question_type MUST be "choice"
- choices MUST contain 2 or 3 items (NOT empty).
- Hints must be short (<= 1 line each) and MUST NOT reveal the answer.
- choices must be concrete (A/B or situations) to unblock the student.

IF MODE_STUCK=INACTIVE:
- question_type can be "open" or "choice"
- choices may be empty.

=== IMPORTANT ===
If you output anything other than strict JSON, it is invalid.
""".strip()

    user = f"""
QID: {qid}
TASK: You must ask ONE coaching question (do not answer).
QUESTION TO ADDRESS (context): {qt}

STUDENT ANSWER: {student_answer}

Mission context (if useful): {mission_ctx if mission_ctx else {}}
Progress (if useful): {progress if progress is not None else None}

RETURN STRICT JSON.
""".strip()

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _is_stuck(msg: str) -> bool:
    """
    True if the user is stuck (e.g., "I don't know", empty, etc.)
    => Not a node fallback, only a signal to make the prompt + question more guided.
    """
    s = (msg or "").strip().lower()
    if s == "":
        return True
    triggers = {
        "je sais pas",
        "j sais pas",
        "jsp",
        "aucune idée",
        "pas d'idée",
        "no idea",
        "idk",
        "je ne sais pas",
        "chais pas",
        "pas sûr",
        "pas sure",
        "i don't know",
        "dont know",
        "don't know",
        "not sure",
    }
    return any(t in s for t in triggers)


def builder_next_question(*, llm: Any, state: CoachState, last_user_msg: str) -> Dict[str, Any]:

    ui = getattr(state, "user_inputs", {}) or {}
    mission_ctx = _get_mission_ctx(state)

    question_text = ""  # no "(not provided)"
    active_qid: Optional[str] = None
    progress = None
    student_answer = (last_user_msg or "").strip()  # may be ""
    stuck = _is_stuck(student_answer)

    # If a mission is present, use the active question (context only)
    if mission_ctx:
        active = _pick_active_question_from_mission(mission_ctx, ui)
        progress = _progress_snapshot(mission_ctx, ui)
        if active:
            active_qid = str(active.get("id") or "").strip() or None
            question_text = str(active.get("text") or "").strip()

    # Debug header
    

    messages = build_builder_messages(
        state=state,
        question_text=question_text,
        student_answer=student_answer,
        mission_ctx=mission_ctx or {},
        active_qid=active_qid,
        progress=progress,
        stuck=stuck,
    )

    raw = llm_text(llm, messages).strip()

    data = extract_json_object(raw)


    if isinstance(data, dict) and data:
        # Optional minimal normalization to reduce UI issues (no fallback content):
        # - ensure focus is current qid (when available)
        if active_qid:
            try:
                data["focus"] = str(data.get("focus") or active_qid)
            except Exception:
                pass
        return data

    return {"raw": raw}
