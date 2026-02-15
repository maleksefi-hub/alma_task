# app/agents/progress_eval.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
import json

from app.llm.text import llm_text
from app.agents.critic import extract_json_object  # already in your project


_ALLOWED_VERDICTS = {"approve", "builder", "critic", "help"}


def _safe_str(x: Any) -> str:
    try:
        return (x or "").strip() if isinstance(x, str) else str(x).strip()
    except Exception:
        return ""


def _clamp01(x: Any, default: float = 0.5) -> float:
    try:
        f = float(x)
    except Exception:
        return float(default)
    if f < 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


def _truncate(s: str, n: int) -> str:
    s = _safe_str(s)
    if not s:
        return ""
    return s[:n] + ("…" if len(s) > n else "")


def _build_objectives(mission_ctx: Dict[str, Any], prompt_obj: str) -> List[str]:
    """
    Prefer mission_ctx.problematic.learning_objectives if present, else fallback to the prompt.
    """
    pb = mission_ctx.get("problematic") or {}
    lo = pb.get("learning_objectives")
    objectives: List[str] = []

    if isinstance(lo, list):
        for item in lo:
            s = _safe_str(item)
            if s:
                objectives.append(s)

    if not objectives and prompt_obj:
        objectives = [prompt_obj]

    # limit to avoid huge token usage
    return objectives[:4]


def _normalize_coverage(coverage: Any, objectives: List[str]) -> List[Dict[str, Any]]:
    """
    coverage: list of {objective, score(0|1|2), note}
    Ensure structure and optionally ensure at least one item if objectives exist.
    """
    out: List[Dict[str, Any]] = []
    if isinstance(coverage, list):
        for it in coverage:
            if not isinstance(it, dict):
                continue
            obj = _safe_str(it.get("objective"))
            note = _safe_str(it.get("note"))
            score = it.get("score")
            try:
                score_i = int(score)
            except Exception:
                score_i = 1
            if score_i not in (0, 1, 2):
                score_i = 1
            if obj:
                out.append({"objective": obj, "score": score_i, "note": note})
    # If empty but we have objectives, create a minimal coverage list
    if not out and objectives:
        out = [{"objective": objectives[0], "score": 1, "note": "Partial coverage."}]
    return out[:6]


def _normalize_str_list(x: Any, max_items: int) -> List[str]:
    if not isinstance(x, list):
        return []
    out: List[str] = []
    for it in x:
        s = _safe_str(it)
        if s:
            out.append(s)
    return out[:max_items]


def _normalize_next_step(x: Any) -> Dict[str, str]:
    if isinstance(x, dict):
        action = _safe_str(x.get("action"))
        why = _safe_str(x.get("why"))
        if action:
            return {"action": action, "why": why or "To improve learning progress."}
    # fallback
    return {"action": "Add one missing key idea in your own words.", "why": "Coverage is incomplete."}


def progress_eval_v1v2(
    *,
    llm: Any,
    mission_ctx: Dict[str, Any],
    v1_text: str,
    v2_text: str,
) -> Dict[str, Any]:
    """
    Evaluate learning progress from V1 to V2.
    Returns a STRICT JSON-like dict + "raw" for debug.
    No rewriting. No full solution.
    """

    mission_ctx = mission_ctx or {}
    prompt_obj = _safe_str(((mission_ctx.get("problematic") or {}).get("prompt") or ""))

    objectives = _build_objectives(mission_ctx, prompt_obj)
    objectives_txt = "\n".join([f"- {o}" for o in objectives]) if objectives else "- (not provided)"

    # Token safety: truncate long versions
    v1_t = _truncate(v1_text, 2500)
    v2_t = _truncate(v2_text, 2500)

    system_msg = """
You are the "Progress Evaluator" of an AI learning coach system (ALMA).

Core philosophy:
- The goal is NOT to give the final solution.
- The goal is to collaborate with the student, push them to think, and extend their knowledge.
- Prefer reflective questions, small next steps, and clear feedback over long explanations.

Two internal agents exist:
1) BUILDER (scaffold):
   - helps the student progress with small steps
   - asks targeted, guiding questions
   - suggests what to add/clarify, without solving everything

2) CRITIC (challenge):
   - points out confusion, wrong assumptions, contradictions
   - asks a probing question that forces reasoning
   - can give a counter-example, but still avoids full solutions

As Progress Evaluator, you decide which direction to take next:
- "approve" if V2 shows solid understanding at this level.
- "builder" if V2 is close but missing pieces → scaffold next.
- "critic" if V2 contains conceptual confusion → challenge reasoning.
- "help" if V2 is too vague/empty → give hints + an easy question.

You MUST:
- Evaluate learning progress from V1 to V2 (not only text quality).
- Keep feedback short, actionable, and student-centered.
- Output ONLY valid JSON. No markdown. No extra text.
""".strip()

    user_msg = f"""
Mission/problem prompt:
{prompt_obj or "(not provided)"}

Learning objectives to check (if present):
{objectives_txt}

V1:
{v1_t}

V2:
{v2_t}

Return ONLY valid JSON with keys:
verdict: one of ["approve","builder","critic","help"]
coverage: list of objects {{"objective":str,"score":0|1|2,"note":str}}
strengths: list[str] (max 3)
gaps: list[str] (max 3)
next_step: {{"action":str,"why":str}}   # ONE action only
reflective_question: str               # ONE question only, ends with "?"
confidence: float 0..1
""".strip()

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    raw = llm_text(llm, messages).strip()
    data = extract_json_object(raw) or {}

    # -------------------
    # Minimal strict guards
    # -------------------
    verdict = _safe_str(data.get("verdict")).lower()
    if verdict not in _ALLOWED_VERDICTS:
        verdict = "builder"

    coverage = _normalize_coverage(data.get("coverage"), objectives)
    strengths = _normalize_str_list(data.get("strengths"), 3)
    gaps = _normalize_str_list(data.get("gaps"), 3)
    next_step = _normalize_next_step(data.get("next_step"))

    rq = _safe_str(data.get("reflective_question"))
    if not rq:
        rq = "What is the biggest difference between classification and regression?"
    if not rq.endswith("?"):
        rq = rq + "?"

    conf = _clamp01(data.get("confidence"), default=0.5)

    out: Dict[str, Any] = {
        "verdict": verdict,
        "coverage": coverage,
        "strengths": strengths,
        "gaps": gaps,
        "next_step": next_step,
        "reflective_question": rq,
        "confidence": conf,
        # keep raw for UI debug expander (same pattern as your other agents)
        "raw": raw,
    }

    return out
