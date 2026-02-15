# app/agents/intent.py
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple, Literal

from app.state import CoachState

# ==========================================================
# Intent routing (LLM + heuristic fallback)
# ==========================================================
Intent = Literal["normal", "definition", "compare", "help", "answer"]

_INTENT_SYSTEM = """\
You are an intent router for a pedagogical assisatant of ai students .
Decide the PRIMARY intent of the user's message.

Intents:
- definition : asks to "define / what is / explain X"
- compare    : asks for a comparison / difference / vs (A vs B)
- help       : user is stuck ("I don't know", "idk", "?") and implicitly asks for help
- answer     : user asks "answer this question" / "give the answer"
- normal     : everything else (goal, discussion, clarification, etc.)

Constraints:
- If message = "jsp" (or equivalent), intent is help.
- If the message contains "difference", "compare", "vs", "distinguish", intent=compare.
- If ambiguous, choose normal.

STRICT JSON output only (nothing else):
{
  "intent": "normal|definition|compare|help|answer",
  "term": "main term or empty",
  "a": "term A (compare) or empty",
  "b": "term B (compare) or empty",
  "confidence": 0.0-1.0
}
"""


# ==========================================================
# Normalization (important for "jsp")
# ==========================================================
def normalize_user_msg(msg: str) -> str:
    s = (msg or "").strip()
    sl = s.lower().strip()

    if sl in ("jsp", "jsp.", "jsp!", "jsp?", "j'sais pas", "chais pas", "jsais pas"):
        return "i don't know"

    # small useful normalizations
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_idk(msg: str) -> bool:
    sl = normalize_user_msg(msg).lower()
    return sl in ("i don't know", "idk", "?", "??", "???", "no idea")


def looks_like_frustration(msg: str) -> bool:
    # frustration = empty / ultra short / IDK
    return is_idk(msg)


# ==========================================================
# JSON extraction helper for the LLM router
# ==========================================================
def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = text.strip()

    # try strict json
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # try best-effort { ... }
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ==========================================================
# Heuristic router
# ==========================================================
def heuristic_intent(msg: str) -> Tuple[Intent, Dict[str, str], float]:
    s = normalize_user_msg(msg)
    sl = s.lower()

    if is_idk(s):
        return ("help", {}, 0.99)

    # compare
    if any(x in sl for x in ["difference", "distinguish", "compar", " vs ", " versus "]):
        a, b = "", ""
        m = re.search(r"between\s+(.+?)\s+and\s+(.+)$", sl)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
        else:
            m2 = re.search(r"(.+?)\s+vs\s+(.+)$", sl)
            if m2:
                a, b = m2.group(1).strip(), m2.group(2).strip()
        return ("compare", {"a": a, "b": b}, 0.75)

    # definition
    if any(
        x in sl
        for x in [
            "definition",
            "define",
            "what is",
            "what's",
            "explain",
        ]
    ):
        return ("definition", {}, 0.75)

    # answer
    if any(
        x in sl
        for x in [
            "answer this question",
            "answer the question",
            "give the answer",
            "just answer",
        ]
    ):
        return ("answer", {}, 0.70)

    return ("normal", {}, 0.55)


def route_intent(llm: Any, msg: str) -> Tuple[Intent, Dict[str, str], float]:
    """
    Returns (intent, slots, confidence).
    slots may contain: term, a, b
    """
    s = normalize_user_msg(msg)
    if not s:
        return ("normal", {}, 0.0)

    # fast path
    intent_h, slots_h, conf_h = heuristic_intent(s)
    if conf_h >= 0.95:
        return (intent_h, slots_h, conf_h)

    # LLM router
    raw = (llm_text_wrapper(llm, _INTENT_SYSTEM, s) or "").strip()

    obj = extract_json_obj(raw)
    if not obj:
        # heuristic fallback
        return (intent_h, slots_h, conf_h)

    intent = str(obj.get("intent") or "normal").strip().lower()
    if intent not in ("normal", "definition", "compare", "help", "answer"):
        intent = "normal"

    slots: Dict[str, str] = {}
    for k in ("term", "a", "b"):
        v = str(obj.get(k) or "").strip()
        if v:
            slots[k] = v

    try:
        conf = float(obj.get("confidence", conf_h))
    except Exception:
        conf = conf_h
    conf = max(0.0, min(1.0, conf))

    # safeguard: jsp/idk must be help
    if is_idk(s):
        return ("help", {}, 0.99)

    return (intent, slots, conf)


# ==========================================================
# State getters/setters for intent
# ==========================================================
def set_intent(
    state: CoachState,
    intent: Intent,
    slots: Optional[Dict[str, str]] = None,
    conf: float = 0.0,
) -> None:
    state.user_inputs = dict(state.user_inputs or {})
    state.user_inputs["_intent"] = intent
    state.user_inputs["_intent_conf"] = float(conf)
    if slots:
        for k in ("term", "a", "b"):
            if k in slots and slots[k]:
                state.user_inputs[f"_intent_{k}"] = slots[k]


def get_intent(state: CoachState) -> Intent:
    ui = state.user_inputs or {}
    v = (ui.get("_intent") or "normal").strip().lower()
    return v if v in ("normal", "definition", "compare", "help", "answer") else "normal"


def get_intent_slot(state: CoachState, key: str) -> str:
    ui = state.user_inputs or {}
    return str(ui.get(f"_intent_{key}") or "").strip()


# ==========================================================
# Small helpers for definition / compare
# (moved here because used by define/compare nodes)
# ==========================================================
def extract_definition_term(msg: str) -> str:
    s = normalize_user_msg(msg)
    sl = s.lower()

    m = re.search(r"(?:what is|define|definition of|explain)\s+(.+)$", sl)
    if m:
        return m.group(1).strip(" .?!:;")

    if "machine learning" in sl or re.search(r"\bml\b", sl):
        return "machine learning"
    if "artificial intelligence" in sl or re.search(r"\bai\b", sl):
        return "artificial intelligence"
    return s.strip()[:80] if s else "machine learning"


def extract_compare_terms(msg: str, slots: Dict[str, str]) -> Tuple[str, str]:
    a = (slots.get("a") or "").strip()
    b = (slots.get("b") or "").strip()
    if a and b:
        return (a, b)

    s = normalize_user_msg(msg).lower()
    m = re.search(r"difference between\s+(.+?)\s+and\s+(.+)$", s)
    if m:
        return (m.group(1).strip(" .?!:;"), m.group(2).strip(" .?!:;"))

    m2 = re.search(r"(.+?)\s+vs\s+(.+)$", s)
    if m2:
        return (m2.group(1).strip(" .?!:;"), m2.group(2).strip(" .?!:;"))

    if "deep learning" in s and "machine learning" in s:
        return ("machine learning", "deep learning")

    return ("A", "B")


# ==========================================================
# Small internal wrapper: avoid importing llm_text here
# to keep module decoupled & avoid circular deps.
# You inject a proper llm_text from graph.py by monkey-patching this.
# ==========================================================
_llm_text_fn = None


def set_llm_text_fn(fn) -> None:
    """
    Call this once from graph.py:
        from app.llm.text import llm_text
        from app.agents import intent as intent_mod
        intent_mod.set_llm_text_fn(llm_text)
    """
    global _llm_text_fn
    _llm_text_fn = fn


def llm_text_wrapper(llm: Any, system_prompt: str, user_msg: str) -> str:
    if _llm_text_fn is None:
        # Fail safe: no LLM routing if not wired
        return ""
    return _llm_text_fn(
        llm,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User message:\n{user_msg}\n"},
        ],
    )
