# app/agents/suggester.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
import json
import re

from app.llm.text import llm_text


# ==========================================================
# Utils
# ==========================================================
def _safe_str(x: Any, max_len: int = 1200) -> str:
    s = "" if x is None else str(x)
    s = " ".join(s.split()).strip()
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def _last_k_messages(chat: Any, k: int = 4) -> List[Dict[str, str]]:
    """
    Returns last k messages as [{"role": "...", "content": "..."}]
    Accepts state.chat items being dataclass-like or dict-like.
    Only keeps user/assistant roles.
    """
    if not chat:
        return []
    tmp: List[Dict[str, str]] = []
    for t in chat:
        role = getattr(t, "role", None) or (t.get("role") if isinstance(t, dict) else None)
        content = getattr(t, "content", None) or (t.get("content") if isinstance(t, dict) else "")
        role = (role or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        c = _safe_str(content, 1600)
        if not c:
            continue
        tmp.append({"role": role, "content": c})

    return tmp[-k:] if tmp else []


def _extract_json(text: str) -> Any:
    """
    Robust-ish JSON extraction:
      - parse full output
      - else parse first [...] array
      - else parse first {...} object
    """
    if not text:
        return None
    s = text.strip()

    # direct
    try:
        return json.loads(s)
    except Exception:
        pass

    # first array
    m = re.search(r"\[.*\]", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    # first object
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return None


def _dedup_keep3(items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    dedup: List[Dict[str, str]] = []
    seen = set()
    for it in items:
        v = (it.get("value") or "").strip().lower()
        if not v or v in seen:
            continue
        seen.add(v)
        dedup.append(it)
        if len(dedup) == 3:
            break
    return dedup


# ==========================================================
# Prompt (ENGLISH)
# ==========================================================
SUGGESTER_SYSTEM = """\
You are the SUGGESTER. The student is stuck/confused: propose 3 clear options to choose from.

Goal:
- Help them move forward immediately without giving the full solution.

Constraints:
- EXACTLY 3 options.
- Each option = short, concrete action (<= 12 words).
- Each option must be different (different angle).
- No step-by-step plan, no full solution.
- Use the conversation history (last 4 messages) to be relevant.

STRICT JSON output: a LIST of 3 objects, nothing else:

[
  {"field":"next_step","value":"...","why":"..."},
  {"field":"next_step","value":"...","why":"..."},
  {"field":"next_step","value":"...","why":"..."}
]

Quality rules:
- "value" = clickable text (short).
- "why" = 1 sentence (benefit).
"""


def _build_messages(*, objective: str, chat_tail4: List[Dict[str, str]], context: Dict[str, Any]) -> List[Dict[str, str]]:
    # context: keep only user_inputs that are safe/small
    ctx_small: Dict[str, Any] = {}
    for k, v in (context or {}).items():
        # ignore routing/meta keys (start with "_")
        if str(k).startswith("_"):
            continue
        # keep a few known BU keys; keep others if short
        if k in (
            "location",
            "horizon",
            "granularity",
            "unit",
            "success_metric",
            "success_threshold",
            "error_costs",
            "stakeholders",
        ):
            ctx_small[k] = v
        else:
            # keep small scalar values only
            if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 120:
                ctx_small[k] = v

    user_prompt = (
        f"OBJECTIVE:\n{_safe_str(objective, 400)}\n\n"
        f"CONTEXT (optional):\n{json.dumps(ctx_small, ensure_ascii=False, indent=2) if ctx_small else '{}'}\n\n"
        "HISTORY (last 4 messages):\n"
        + "\n".join([f"- {m['role']}: {m['content']}" for m in chat_tail4])
        + "\n\n"
        "Give 3 different, actionable options."
    )

    # Important: include tail as chat context (so the model sees the actual last turns)
    return [{"role": "system", "content": SUGGESTER_SYSTEM}] + chat_tail4 + [{"role": "user", "content": user_prompt}]


# ==========================================================
# Public API used by graph.py
# ==========================================================
def suggest_top3(llm: Any, objective: str, context: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """
    Called by suggester_node in graph.py

    Expectation:
      - Uses last 4 turns from context["chat"] if provided,
        else uses context["chat_tail"] if present,
        else returns [] (no fallbacks).

    Recommended usage in graph.py:
      context can be state.user_inputs, BUT to use history you should pass chat too:
        suggest_top3(llm, objective=obj, context={"user_inputs": ..., "chat": state.chat})

    However, to remain compatible with your current graph.py (where context=ctx),
    we also accept "chat_tail" inside context if UI/graph provides it.
    """
    context = context or {}

    # 1) Try to read chat from context (best)
    chat_any = context.get("chat")
    if chat_any is None:
        # 2) Or accept an already-prepared chat_tail list
        chat_tail4 = context.get("chat_tail")
        if isinstance(chat_tail4, list):
            # normalize format
            normalized: List[Dict[str, str]] = []
            for m in chat_tail4[-4:]:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "").strip().lower()
                if role not in ("user", "assistant"):
                    continue
                normalized.append({"role": role, "content": _safe_str(m.get("content"), 1600)})
            chat_tail4 = normalized
        else:
            chat_tail4 = []
    else:
        chat_tail4 = _last_k_messages(chat_any, k=4)

    messages = _build_messages(
        objective=objective,
        chat_tail4=chat_tail4,
        context=context,
    )

    raw = llm_text(llm, messages).strip()
    data = _extract_json(raw)

    suggestions: List[Dict[str, str]] = []

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("suggestions"), list):
        items = data["suggestions"]
    else:
        items = []

    for it in items:
        if not isinstance(it, dict):
            continue
        field = str(it.get("field") or "next_step").strip() or "next_step"
        value = _safe_str(it.get("value"), 80)
        why = _safe_str(it.get("why"), 240)
        if not value:
            continue
        if not why:
            # keep minimal default text (still no "fallback suggestions")
            why = "Alternative to move forward without getting stuck."
        suggestions.append({"field": field, "value": value, "why": why})

    suggestions = _dedup_keep3(suggestions)

    return suggestions
