# app/agents/critic.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import json
import re
from dataclasses import dataclass

from app.state import CoachState
from app.llm.text import llm_text


# ==========================================================
# JSON extraction (robust, NO content injection)
# ==========================================================
def _strip_code_fences(s: str) -> str:
    """Remove markdown fences ```json ... ``` / ``` ... ``` (best-effort)."""
    if not s:
        return ""
    s = s.strip()
    s = re.sub(r"^\s*```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def _extract_first_balanced_braces(s: str) -> Optional[str]:
    """
    Return first balanced {...} block, ignoring braces inside JSON strings.
    """
    if not s:
        return None
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    esc = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_str:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    return None


def _next_non_space(s: str, j: int) -> str:
    n = len(s)
    while j < n and s[j].isspace():
        j += 1
    return s[j] if j < n else ""


def _repair_unescaped_quotes_in_strings(json_like: str) -> str:
    """
    Heuristic repair:
    Inside a JSON string, if we see an unescaped " that is NOT a real string terminator,
    we escape it as \".

    A quote is treated as a real terminator if the next non-space char is one of:
    , } ] :
    """
    s = json_like or ""
    out: List[str] = []
    in_str = False
    esc = False
    n = len(s)

    i = 0
    while i < n:
        ch = s[i]
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                nxt = _next_non_space(s, i + 1)
                if nxt in [",", "}", "]", ":"] or nxt == "":
                    out.append(ch)
                    in_str = False
                else:
                    out.append('\\"')  # escape inner quote
            else:
                out.append(ch)
        else:
            if ch == '"':
                out.append(ch)
                in_str = True
            else:
                out.append(ch)
        i += 1

    return "".join(out)


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Try:
    1) direct json.loads (after fence stripping)
    2) first balanced {...} block
    3) greedy {...} fallback
    + repair pass for unescaped quotes inside strings (NO content injection)
    """
    if not text:
        return {}

    s = _strip_code_fences(text)

    # 1) direct
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        # repair & retry
        try:
            obj = json.loads(_repair_unescaped_quotes_in_strings(s))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            pass

    # 2) balanced block
    block = _extract_first_balanced_braces(s)
    if block:
        block2 = _strip_code_fences(block)
        try:
            obj = json.loads(block2)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            # repair & retry
            try:
                obj = json.loads(_repair_unescaped_quotes_in_strings(block2))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}

    # 3) greedy fallback
    m2 = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m2:
        return {}

    block3 = _strip_code_fences(m2.group(0).strip())
    try:
        obj = json.loads(block3)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        # repair & retry
        try:
            obj = json.loads(_repair_unescaped_quotes_in_strings(block3))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


# ==========================================================
# Style / meta
# ==========================================================
def _contract_dict(state: Any) -> Dict[str, Any]:
    cc = getattr(state, "collab_contract", None)
    if cc is None:
        return {}
    if hasattr(cc, "model_dump"):
        try:
            return dict(cc.model_dump())
        except Exception:
            return {}
    if isinstance(cc, dict):
        return cc
    return {}


@dataclass
class TeacherStyle:
    challenge_level: str = "medium"  # soft|medium|hard
    ask_justification: str = "critical_only"  # always|critical_only|never


def resolve_style_from_state(state: Any) -> TeacherStyle:
    c = _contract_dict(state)
    return TeacherStyle(
        challenge_level=str(c.get("challenge_level", "medium")),
        ask_justification=str(c.get("ask_justification", "critical_only")),
    )


def _ui_meta(state: Any) -> Dict[str, Any]:
    ui = getattr(state, "user_inputs", None) or {}
    keep: Dict[str, Any] = {}
    for k in (
        "_mode",
        "_last_policy",
        "_builder_turns",
        "_critic_cooldown",
        "_must_revise",
        "_active_qid",
        "_intent",
        "_intent_conf",
    ):
        if k in ui:
            keep[k] = ui.get(k)
    return keep


def _safe_str(x: Any, max_len: int = 1500) -> str:
    s = "" if x is None else str(x)
    s = s.strip()
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def _chat_tail_user_only(chat: List[Any], n: int = 6) -> List[Dict[str, str]]:
    """
    Keep only USER turns to reduce imitation of prior assistant formatting.
    """
    if not chat:
        return []
    out: List[Dict[str, str]] = []
    for t in chat[-n:]:
        role = getattr(t, "role", None) or (t.get("role") if isinstance(t, dict) else None)
        content = getattr(t, "content", None) or (t.get("content") if isinstance(t, dict) else "")
        if str(role).strip().lower() != "user":
            continue
        out.append({"role": "user", "content": _safe_str(content, 2000)})
    return out


# ==========================================================
# Mission helpers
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


def _q_text(q: Dict[str, Any]) -> str:
    return str(q.get("q") or q.get("text") or "").strip()


def _pick_active_question(mission_ctx: Dict[str, Any], ui: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = mission_ctx.get("problematic") or {}
    qs = prob.get("questions") or []
    if not isinstance(qs, list):
        return None

    active_qid = str(ui.get("_active_qid") or "").strip()
    if active_qid:
        for q in qs:
            if isinstance(q, dict) and str(q.get("id") or "").strip() == active_qid:
                return {"id": active_qid, "text": _q_text(q), "tags": q.get("tags") or []}

    for q in qs:
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or "").strip()
        qt = _q_text(q)
        if not qid or not qt:
            continue
        if _answer_value(ui, qid) == "":
            return {"id": qid, "text": qt, "tags": q.get("tags") or []}

    return None


# ==========================================================
# CRITIC prompt (LLM must output JSON) + FEW-SHOT (ALMA-ready)
# ==========================================================
CRITIC_SYSTEM = """\
You are an AI teacher for a beginner student.

GOAL (ALMA collaboration):
- Do NOT just judge the answer.
- Your job is to trigger COLLABORATION by requiring the student to act next:
  explain, justify with something concrete, or revise their answer (V2).

Scope:
- Critique ONLY the student's answer to the ACTIVE QUESTION (do not change the question).
- Do NOT provide the full solution.
- Focus on precision, testability, missing key elements, and alignment with the problem statement.

Mandatory:
- The Problem Statement ("problematic") is mandatory.
- You MUST explicitly connect your feedback to it in "link_to_problematic".

COLLABORATION REQUIREMENT (MANDATORY):
- Your output MUST demand ONE concrete student action next:
  (A) Explain (why/how) using a key term from the anchor,
  (B) Justify using ONE concrete evidence/test/example/metric,
  (C) Revise: rewrite the answer as a better V2 (short + testable).
- The field "question" MUST be a revision request (ask for V2), not a generic question.
- If the student answer is empty or too vague: ask for a minimal first attempt AND one justification.

ANTI-IMITATION RULE (IMPORTANT):
- The examples below are SCHEMATIC templates with placeholders.
- Do NOT copy their wording.
- Use the SAME JSON SHAPE, but write new content based on the student's answer.

STRICT OUTPUT:
- Output MUST be STRICT JSON only (one object), no extra text, no markdown.
- The output MUST start with '{' and end with '}'.
- Every value MUST be a JSON string (double-quoted).
  Forbidden: arrays [], nested objects {}, non-string values.
- If you need bullets, write them inside ONE string using '\\n', e.g.
  "problem": "- point 1\\n- point 2"
- All fields must exist and be non-empty.
- "quote" must be an exact substring copied from the student's answer
  (or from '<empty answer>' if the answer is empty).

Required fields (all required):
1) "quote": Exact excerpt copied from the student's answer (8–25 words if possible).
2) "problem": 2 to 4 concrete issues, justified by what appears in the quote.
3) "counter_argument": A realistic scenario showing how the answer fails or is insufficient.
4) "expected_answer": A short, testable V2 format (structure + minimum content), WITHOUT writing the full answer.
5) "anchor": 3–12 exact words copied from the context (question or student answer).
6) "question": ONE prompt that asks the student to REVISE their answer into V2 (max 2 sentences),
               reusing the anchor and requiring explain/justify.
7) "link_to_problematic": ONE sentence explaining how this correction supports the mandatory problem statement.
8) "why": One-sentence root cause diagnosis (too vague, not testable, missing key info, confusion, etc.).

Global guardrails:
- If you are not 100% sure it is wrong, critique precision/testability instead.
- Never invent what the student thinks/said.
JSON STRING SAFETY (MANDATORY):
- Never write a double-quote character (") inside any JSON string value unless you escape it as \\"
- Prefer using single quotes 'like this' or backticks `like this` inside string values.
- Example: write 'Whites, Lights, Darks' instead of "Whites, Lights, Darks".
"""


def build_critic_messages(
    *,
    state: Any,
    mission_ctx: Optional[Dict[str, Any]],
    active_q: Dict[str, Any],
    student_answer: str,
) -> List[Dict[str, str]]:
    style = resolve_style_from_state(state)
    meta = _ui_meta(state)

    # Avoid assistant history imitation: keep only user turns
    tail = _chat_tail_user_only(getattr(state, "chat", []) or [], n=6)

    mission_title = str((mission_ctx or {}).get("title") or "").strip()
    mission_level = str((mission_ctx or {}).get("level") or "").strip()
    mission_story = str((mission_ctx or {}).get("story") or "").strip()

    prob = (mission_ctx or {}).get("problematic") or {}
    prob_prompt = str(prob.get("prompt") or "").strip()

    must_revise = bool(meta.get("_must_revise"))

    user_content = (
        "PROBLEM STATEMENT (MANDATORY — you must reference it in link_to_problematic):\n"
        f"{prob_prompt or '(missing problem statement)'}\n\n"
        "RULE: link_to_problematic must be ONE sentence explaining how your feedback supports the problem statement.\n\n"
        "PARAMETERS:\n"
        f"- challenge_level={style.challenge_level}\n"
        f"- ask_justification={style.ask_justification}\n"
        f"- must_revise={must_revise}\n"
        f"- meta={meta}\n\n"
        "COLLAB MODE RULE:\n"
        "- Your 'question' must request a V2 revision. If must_revise=True, make it explicit: 'Write a V2 answer now...'.\n"
        "- Your V2 request must force explain or justify (one concrete evidence/test/example/metric).\n\n"
        "CONTEXT:\n"
        f"- title={mission_title}\n"
        f"- level={mission_level}\n"
        f"- story={mission_story}\n\n"
        "ACTIVE QUESTION (DO NOT CHANGE):\n"
        f"- id={active_q.get('id','')}\n"
        f"- text={active_q.get('text','')}\n\n"
        "STUDENT ANSWER (to critique):\n"
        f"{_safe_str(student_answer, 1600)}\n"
    )

    return [{"role": "system", "content": CRITIC_SYSTEM}] + tail + [{"role": "user", "content": user_content}]


# ==========================================================
# Schema validation (non-empty + link present + collaborative V2 request)
# ==========================================================
_REQUIRED_KEYS = {
    "quote",
    "problem",
    "counter_argument",
    "anchor",
    "question",
    "expected_answer",
    "link_to_problematic",
    "why",
}


def _normalize_llm_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    UI-friendly: required keys exist as strings.
    No invention: missing keys become "".
    """
    out: Dict[str, Any] = {}
    for k in _REQUIRED_KEYS:
        v = d.get(k, "")
        out[k] = v.strip() if isinstance(v, str) else (str(v).strip() if v is not None else "")
    return out


def _looks_like_v2_revision_request(q: str) -> bool:
    """
    Best-effort: ensure the 'question' asks for revision/v2 (collaboration visible).
    Keep this permissive to avoid false negatives.
    """
    s = (q or "").lower()
    triggers = [
        "v2",
        "rewrite",
        "revise",
        "improve",
        "update your answer",
        "write a v2",
        "réécris",
        "corrige",
        "améliore",
        "réviser",
        "version 2",
    ]
    return any(t in s for t in triggers)


# ---- NEW: robust quote match helpers ----
def _normalize_quotes_and_ws(s: str) -> str:
    """Normalize whitespace + common quote variants (no content injection)."""
    s = (s or "").strip()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s+", " ", s)
    return s


def _quote_matches_answer(answer: str, quote: str) -> bool:
    """
    Allow tiny formatting differences that frequently cause false negatives:
    - smart quotes vs ascii quotes
    - extra trailing punctuation in quote (., 。)
    - optional wrapping quotes around tokens
    """
    ans = _normalize_quotes_and_ws(answer)
    qt = _normalize_quotes_and_ws(quote)

    if not ans or not qt:
        return False

    # fast path: exact substring after ws normalization
    if qt in ans:
        return True

    # tolerate trailing punctuation on quote
    qt2 = re.sub(r"[.。]+$", "", qt).strip()
    if qt2 and qt2 in ans:
        return True

    # tolerate quote char differences by removing ' and "
    ans3 = ans.replace("'", "").replace('"', "")
    qt3 = qt2.replace("'", "").replace('"', "")
    if qt3 and qt3 in ans3:
        return True

    return False


def _schema_errors(d: Any, *, student_answer_for_quote: str, must_revise: bool) -> List[str]:
    """Explain why schema is rejected (for debugging + front display)."""
    errs: List[str] = []
    if not isinstance(d, dict) or not d:
        return ["not_a_dict"]

    for k in _REQUIRED_KEYS:
        if k not in d:
            errs.append(f"missing_key:{k}")

    for k in _REQUIRED_KEYS:
        if k in d:
            v = d.get(k)
            if not isinstance(v, str) or not v.strip():
                errs.append(f"empty_or_non_string:{k}")

    # quote substring check (robust)
    ans = (student_answer_for_quote or "").strip()
    q = str(d.get("quote") or "").strip()
    if ans and q and not _quote_matches_answer(ans, q):
        errs.append("quote_not_in_student_answer")

    link = str(d.get("link_to_problematic") or "").strip()
    if link and len(link.split()) < 6:
        errs.append("link_to_problematic_too_short")

    question = str(d.get("question") or "").strip()
    if must_revise and question and not _looks_like_v2_revision_request(question):
        errs.append("question_not_v2_revision")

    return errs


def _is_schema_ok(d: Dict[str, Any], *, student_answer_for_quote: str, must_revise: bool) -> bool:
    """
    Strong validation:
    - dict
    - all required keys present
    - all values are non-empty strings
    - quote is substring of student answer (robust to trivial punctuation/quote differences)
    - link_to_problematic is meaningful
    - question asks for V2 revision (especially when must_revise=True)
    """
    if not isinstance(d, dict) or not d:
        return False

    for k in _REQUIRED_KEYS:
        if k not in d:
            return False

    for k in _REQUIRED_KEYS:
        v = d.get(k)
        if not isinstance(v, str) or not v.strip():
            return False

    ans = (student_answer_for_quote or "").strip()
    q = str(d.get("quote") or "").strip()
    if ans and q and not _quote_matches_answer(ans, q):
        return False

    link = str(d.get("link_to_problematic") or "").strip()
    if len(link.split()) < 6:
        return False

    question = str(d.get("question") or "").strip()
    if must_revise and not _looks_like_v2_revision_request(question):
        return False

    return True


# ==========================================================
# Public API
# ==========================================================
def critic_turn_question(
    *,
    llm: Any,
    state: CoachState,
    qid: str,
    question_text: str,
    student_answer: str,
) -> Dict[str, Any]:
    """
    - 1 LLM call only
    - Try parse JSON
    - If invalid: return raw + debug details (so front can show why it fell back)
    """
    mission_ctx = _get_mission_ctx(state)
    meta = _ui_meta(state)
    must_revise = bool(meta.get("_must_revise"))

    active_q = {
        "id": (qid or "").strip() or "(unknown)",
        "text": (question_text or "").strip() or "(question not provided)",
    }

    ans_raw = (student_answer or "").strip()
    # Important: if answer is empty, we still need a quote substring to be possible.
    ans_for_llm = ans_raw if ans_raw else "<empty answer>"

    messages = build_critic_messages(
        state=state,
        mission_ctx=mission_ctx,
        active_q=active_q,
        student_answer=ans_for_llm,
    )

    # --------- SINGLE LLM CALL ----------
    txt = llm_text(llm, messages)
    txt = "" if txt is None else str(txt)



    data = extract_json_object(txt)

    if isinstance(data, dict) and _is_schema_ok(
        data, student_answer_for_quote=ans_for_llm, must_revise=must_revise
    ):
        return _normalize_llm_dict(data)

    # Debug payload: let the front see why we rejected it
    errs = _schema_errors(data, student_answer_for_quote=ans_for_llm, must_revise=must_revise)
    return {
        "raw": txt,
        "parse_ok": isinstance(data, dict) and bool(data),
        "schema_errors": errs,
        "parsed": data if isinstance(data, dict) else {},
        "student_answer": ans_for_llm,
        "qid": active_q.get("id", ""),
    }


# ==========================================================
# Backward-compatible API
# ==========================================================
def critic_turn(*, llm: Any, state: CoachState, last_user_msg: str) -> Dict[str, Any]:
    ui = getattr(state, "user_inputs", {}) or {}
    mission_ctx = _get_mission_ctx(state)

    if mission_ctx:
        active_q = _pick_active_question(mission_ctx, ui)
        if active_q:
            qid = str(active_q.get("id") or "").strip()
            qtext = str(active_q.get("text") or "").strip()
            stored = _answer_value(ui, qid) if qid else ""
            student_answer = stored if stored else (last_user_msg or "").strip()
            return critic_turn_question(
                llm=llm,
                state=state,
                qid=qid or "(unknown)",
                question_text=qtext or "(unknown question)",
                student_answer=student_answer,
            )

    return critic_turn_question(
        llm=llm,
        state=state,
        qid="(no-qid)",
        question_text="(no active question — general critique)",
        student_answer=(last_user_msg or "").strip(),
    )
