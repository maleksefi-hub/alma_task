# app/agents/router.py
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple

from app.llm.text import llm_text
from app.agents.critic import extract_json_object


ALLOWED_NEXT = {
    "builder",
    "critic",
    "define",
    "compare",
    "help",
    "answer",
    "review_answer",
}

ALLOWED_DEPTH = {"light", "normal", "deep"}
ALLOWED_CRITIC_MODE = {"off", "light", "full"}
ALLOWED_BUILDER_MODE = {"off", "scaffold", "socratic"}


_RE_STUCK = re.compile(
    r"^\s*(?:je\s+sais\s+pas|jsp|idk|i\s+don'?t\s+know|bloqu[eé]|help|aide)\s*[.!?]?\s*$",
    re.IGNORECASE,
)

_RE_DEFINE = re.compile(
    r"^\s*(?:definir|définir|define|definition|définition)\s+(?P<term>.+?)\s*[.!?]?\s*$",
    re.IGNORECASE,
)

_RE_COMPARE_1 = re.compile(
    r"^\s*(?:compare|compar(er|e)|diff(?:e|é)rence(?:s)?\s+entre)\s+(?P<a>.+?)\s+(?:et|vs|versus)\s+(?P<b>.+?)\s*[.!?]?\s*$",
    re.IGNORECASE,
)

_RE_COMPARE_2 = re.compile(
    r"^\s*(?P<a>.+?)\s+(?:vs|versus)\s+(?P<b>.+?)\s*$",
    re.IGNORECASE,
)

_RE_NEW_INTENT_PREFIX = re.compile(
    r"^\s*(?:"
    r"parle(?:z)?\s+moi|"
    r"explique(?:r)?|"
    r"c['’]est\s+quoi|"
    r"what\s+is|"
    r"donne(?:r)?\s+moi|"
    r"tell\s+me\s+about|"
    r"comment|"
    r"pourquoi|"
    r"how|why"
    r")\b",
    re.IGNORECASE,
)


def _is_stuck(msg: str) -> bool:
    return bool(_RE_STUCK.match((msg or "").strip()))


def _extract_define(msg: str) -> str:
    m = _RE_DEFINE.match((msg or "").strip())
    if not m:
        return ""
    return (m.group("term") or "").strip()


def _extract_compare(msg: str) -> Tuple[str, str]:
    s = (msg or "").strip()
    m = _RE_COMPARE_1.match(s)
    if m:
        return (m.group("a").strip(), m.group("b").strip())
    m = _RE_COMPARE_2.match(s)
    if m:
        return (m.group("a").strip(), m.group("b").strip())
    return ("", "")


def _looks_like_new_question(msg: str) -> bool:
    s = (msg or "").strip()
    if not s:
        return False
    if "?" in s:
        return True
    return bool(_RE_NEW_INTENT_PREFIX.match(s))


def _safe_int(x: Any, default: int = 1) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


def _decision(
    next_node: str,
    *,
    depth: str = "normal",
    question_budget: int = 1,
    rag_use: bool = False,
    rag_query: str = "",
    critic_mode: str = "off",
    builder_mode: str = "scaffold",
    term: str = "",
    a: str = "",
    b: str = "",
    why: str = "",
    raw: str = "",
) -> Dict[str, Any]:
    if next_node not in ALLOWED_NEXT:
        next_node = "builder"
    if depth not in ALLOWED_DEPTH:
        depth = "normal"
    question_budget = _clamp(int(question_budget), 0, 2)
    if critic_mode not in ALLOWED_CRITIC_MODE:
        critic_mode = "off"
    if builder_mode not in ALLOWED_BUILDER_MODE:
        builder_mode = "scaffold"

    return {
        "next_node": next_node,
        "depth": depth,
        "question_budget": question_budget,
        "rag": {"use": bool(rag_use), "query": str(rag_query or "").strip()},
        "style": {"critic_mode": critic_mode, "builder_mode": builder_mode},
        "params": {"term": str(term or "").strip(), "a": str(a or "").strip(), "b": str(b or "").strip()},
        "why": str(why or "").strip(),
        "_raw": (raw or "")[:1200],
    }


def llm_router_decide(
    llm: Any,
    *,
    last_user_msg: str,
    mode_systeme: str = "auto",
    last_assistant_text: str = "",
    collab_contract: Optional[Dict[str, Any]] = None,
    eval_kind: str = "",
    active_qid: str = "",
    mission_question_text: str = "",
) -> Dict[str, Any]:
    """
    Returns a STRICT decision dict (best-effort).
    If invalid JSON -> fallback to builder (normal).

     Fixes:
    - Do NOT choose help unless user explicitly stuck.
    - If user asks a NEW question/topic, answer it (even if instructor asked something before).
    """

    collab_contract = collab_contract or {}
    last_assistant_text = (last_assistant_text or "").strip()
    last_user_msg = (last_user_msg or "").strip()

    # -------------------------
    # HARD deterministic routing
    # -------------------------
    if _is_stuck(last_user_msg):
        return _decision(
            "help",
            depth="light",
            question_budget=1,
            builder_mode="off",
            why="User explicitly indicates being stuck.",
        )

    term = _extract_define(last_user_msg)
    if term:
        return _decision(
            "define",
            depth="light",
            question_budget=1,
            rag_use=False,
            term=term,
            why="User asked for a definition.",
        )

    a, b = _extract_compare(last_user_msg)
    if a and b:
        return _decision(
            "compare",
            depth="normal",
            question_budget=1,
            rag_use=False,
            a=a,
            b=b,
            why="User asked to compare two items.",
        )

    # Hint to force review_answer if UI requested it (V1 evaluation)
    review_hint = ""
    if (eval_kind or "").strip().lower() == "review_answer":
        review_hint = f"""
IMPORTANT: The system is currently in review_answer mode.
active_qid={active_qid}
question_text={mission_question_text}
You MUST choose next_node="review_answer" if the user just answered the question.
""".strip()

    prompt = f"""
You are an academic instructor acting as a pedagogical router for an educational system (ALMA).
Your task: choose the next agent to call and the appropriate depth.

You MUST respond with STRICT JSON (one single object), with NO extra text.

Global goal: help the student learn efficiently, without asking too many questions.

CRITICAL RULES (highest priority):
- Choose help ONLY if the student explicitly says they are stuck (idk / "je sais pas" / "I don't know" / "bloqué").
- If the student asks a NEW question/topic (even if you asked something before), do NOT choose help.
  Instead: choose answer (or define/compare if applicable).
- Do not assume "off-topic" == "stuck". A new question is allowed.

Rules:
- Ask at most 2 questions (question_budget <= 2).
- If the request is simple/factual: give a brief response + at most 1 checking question (or 0 if obvious).
- If the user explicitly asks for a direct solution/answer: choose answer + 1 comprehension check.
- If the user asks to be challenged / wants contradictions: choose critic.
- If the response needs structure or is incomplete: choose builder.
- If the user asks "define X": choose define and fill params.term.
- If the user asks "compare A and B": choose compare and fill params.a and params.b.
- If review mode is active: choose review_answer.

Expected JSON schema (ALL fields are required):
{{
  "next_node": "builder|critic|define|compare|help|answer|review_answer",
  "depth": "light|normal|deep",
  "question_budget": 0|1|2,
  "rag": {{"use": true|false, "query": "short string"}},
  "style": {{
    "critic_mode": "off|light|full",
    "builder_mode": "off|scaffold|socratic"
  }},
  "params": {{
    "term": "optional string",
    "a": "optional string",
    "b": "optional string"
  }},
  "why": "one short sentence justification"
}}

{review_hint}

Context:
- system_mode: {mode_systeme}
- last_instructor_message: {json.dumps(last_assistant_text[:600], ensure_ascii=False)}
- collaboration_contract: {json.dumps(collab_contract, ensure_ascii=False)}

Student message:
{last_user_msg}
""".strip()

    raw = llm_text(llm, [{"role": "user", "content": prompt}]).strip()
    d = extract_json_object(raw) or {}

    # ---------- validate + defaults ----------
    nxt = str(d.get("next_node") or "builder").strip().lower()
    if nxt not in ALLOWED_NEXT:
        nxt = "builder"

    if nxt == "help" and not _is_stuck(last_user_msg):
        # If it looks like a new question, answer; else builder scaffold.
        nxt = "answer" if _looks_like_new_question(last_user_msg) else "builder"

    depth = str(d.get("depth") or "normal").strip().lower()
    if depth not in ALLOWED_DEPTH:
        depth = "normal"

    qb = _clamp(_safe_int(d.get("question_budget"), 1), 0, 2)

    rag = d.get("rag") if isinstance(d.get("rag"), dict) else {}
    rag_use = bool(rag.get("use", False))
    rag_query = str(rag.get("query") or "").strip()

    style = d.get("style") if isinstance(d.get("style"), dict) else {}
    critic_mode = str(style.get("critic_mode") or "off").strip().lower()
    builder_mode = str(style.get("builder_mode") or "scaffold").strip().lower()
    if critic_mode not in ALLOWED_CRITIC_MODE:
        critic_mode = "off"
    if builder_mode not in ALLOWED_BUILDER_MODE:
        builder_mode = "scaffold"

    params = d.get("params") if isinstance(d.get("params"), dict) else {}
    out = _decision(
        nxt,
        depth=depth,
        question_budget=qb,
        rag_use=rag_use,
        rag_query=rag_query,
        critic_mode=critic_mode,
        builder_mode=builder_mode,
        term=str(params.get("term") or "").strip(),
        a=str(params.get("a") or "").strip(),
        b=str(params.get("b") or "").strip(),
        why=str(d.get("why") or "").strip(),
        raw=raw,
    )

    # Hard override: if UI says review_answer mode, always route to it
    if (eval_kind or "").strip().lower() == "review_answer":
        out["next_node"] = "review_answer"

    return out
