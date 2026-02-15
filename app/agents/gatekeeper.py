# app/agents/gatekeeper.py
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional
import re

from app.state import CoachState, ChatTurn, DecisionLogItem
from app.agents.intent import normalize_user_msg


# ==========================================================
# Generic heuristics (MISSION-AGNOSTIC)
# ==========================================================

# Structure markers: bullets / headings / key:value lines
_RE_BULLET = re.compile(r"(^|\n)\s*([-•*]|\d+[\)\.])\s+", re.IGNORECASE)
_RE_KEYVAL = re.compile(r"(^|\n)\s*[^:\n]{2,60}\s*:\s*\S+", re.IGNORECASE)

# "Constraints / assumptions" signals
_RE_CONSTRAINT = re.compile(
    r"\b(constraints?|assumptions?|limit(?:ation)?s?|risk(?:s)?|bias|noisy?"
    r"|ocr|latency|time|budget|memory|format|quality|incomplete\s+data|missing\s+data)\b",
    re.IGNORECASE,
)

# "Evaluation / verification" signals (works for ML + non-ML)
_RE_EVAL = re.compile(
    r"\b(metric(?:s)?|score|benchmark|baseline|test|testing|validation|verify|verification"
    r"|measure|measurement|ablation|a/b|experiment(?:s)?|qualitative|quantitative"
    r"|precision|recall|f1|auc|rmse|mae|mse|accuracy)\b",
    re.IGNORECASE,
)

# "Decision / alternative / design choice" signals
_RE_DECISION = re.compile(
    r"\b(choice|decide|decision|option|alternative|vs|rather|approach|strategy|"
    r"rule(?:s)?|heuristic(?:s)?|model|hybrid|rag|pipeline|agent|llm)\b",
    re.IGNORECASE,
)

# "Concrete detail" signals for per-question answers
_RE_CONCRETE = re.compile(
    r"(\d+|%\b|ms\b|s\b|min\b|mb\b|gb\b|example\s*:|for\s+example|e\.g\.)",
    re.IGNORECASE,
)

# If V1 is a full step-by-step procedure, it's usually not a V1 "spec"
_RE_STEPY = re.compile(r"(^|\n)\s*(\d+[\).\s]|[-•*]\s+)", re.IGNORECASE)


def _norm(s: str) -> str:
    return " ".join((s or "").split()).strip()


def _word_count(s: str) -> int:
    return len(re.findall(r"\S+", (s or "").strip()))


def _has(rx: re.Pattern, s: str) -> bool:
    return bool(rx.search(s or ""))


def _steppy(s: str) -> bool:
    lines = (s or "").splitlines()
    bulletish = sum(1 for ln in lines if _RE_STEPY.search(ln))
    return bulletish >= 6  # tolerant: V1 can have bullets; too many => looks like a full procedure


# ==========================================================
# Baseline Draft (Option 1) checks
# ==========================================================

_RE_BASELINE_TITLE = re.compile(
    r"^\s*###\s+shared\s+baseline\s+draft\s*\(v1\)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_RE_GOAL = re.compile(r"(^|\n)\s*-\s*Goal\s*:\s*\S+", re.IGNORECASE)
_RE_ASSUMPTIONS = re.compile(r"(^|\n)\s*-\s*Assumptions\s*/\s*unknowns\s*:\s*$", re.IGNORECASE)
_RE_APPROACH = re.compile(r"(^|\n)\s*-\s*Proposed\s+approach\s*:\s*$", re.IGNORECASE)
_RE_RISKS = re.compile(r"(^|\n)\s*-\s*Risks\s*/\s*limitations\s*:\s*$", re.IGNORECASE)
_RE_CHECKQ = re.compile(r"(^|\n)\s*-\s*Check\s+question\s*:\s*(.+)$", re.IGNORECASE)


def _count_check_questions(v1: str) -> Tuple[int, List[str]]:
    qs: List[str] = []
    for m in _RE_CHECKQ.finditer(v1 or ""):
        q = (m.group(2) or "").strip()
        if q:
            qs.append(q)
    return len(qs), qs


def _baseline_sections_ok(v1: str) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    if not _RE_GOAL.search(v1 or ""):
        missing.append("Goal")
    if not _RE_ASSUMPTIONS.search(v1 or ""):
        missing.append("Assumptions / unknowns")
    if not _RE_APPROACH.search(v1 or ""):
        missing.append("Proposed approach")
    if not _RE_RISKS.search(v1 or ""):
        missing.append("Risks / limitations")

    n_q, qs = _count_check_questions(v1)
    if n_q != 1:
        missing.append("Check question (exactly 1)")
    else:
        if not qs[0].endswith("?"):
            missing.append("Check question must end with '?'")

    return (len(missing) == 0), missing


def _too_long_or_procedural(v1: str) -> bool:
    wc = _word_count(v1)
    return (wc > 260) or (_steppy(v1) and wc > 180)


# ==========================================================
# Mission context helpers
# ==========================================================

def _get_mission_ctx(state: CoachState) -> Optional[Dict[str, Any]]:
    ui = getattr(state, "user_inputs", {}) or {}
    ctx = ui.get("_mission_ctx")
    return ctx if isinstance(ctx, dict) else None


def _mission_questions(mission_ctx: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(mission_ctx, dict):
        return []
    prob = mission_ctx.get("problematic") or {}
    qs = prob.get("questions") or []
    return [q for q in qs if isinstance(q, dict)] if isinstance(qs, list) else []


def _mission_reactivity(mission_ctx: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not isinstance(mission_ctx, dict):
        return {}
    prob = mission_ctx.get("problematic") or {}
    rea = prob.get("reactivity") or {}
    return rea if isinstance(rea, dict) else {}


def _answer_from_ui(ui: Dict[str, Any], qid: str) -> str:
    v = ui.get(qid)
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    return str(v).strip()


# ==========================================================
# V1 extraction
# ==========================================================

def _last_user_chat_text(state: CoachState) -> str:
    for t in reversed(state.chat or []):
        if getattr(t, "role", None) == "user":
            return (t.content or "").strip()
    return (state.chat[-1].content if state.chat else "") or ""


def _extract_v1_from_state(state: CoachState) -> str:
    ui = dict(state.user_inputs or {})
    v1 = (ui.get("v1_draft") or ui.get("mission_v1") or ui.get("mission_v1_text") or "").strip()
    if not v1:
        v1 = normalize_user_msg(_last_user_chat_text(state))
    return v1.strip()


# ==========================================================
# Global V1 checks (MISSION-AGNOSTIC)
# ==========================================================

def _check_min_length(v1: str) -> Tuple[bool, str]:
    ok = _word_count(v1) >= 35 or len(v1) >= 180
    hint = "Add 3–6 short lines: context, approach, constraints, how you validate, risks."
    return ok, hint


def _check_structure(v1: str) -> Tuple[bool, str]:
    ok = _has(_RE_KEYVAL, v1) or _has(_RE_BULLET, v1)
    hint = "Add structure (bullets or `key: value` lines) so it's readable and testable."
    return ok, hint


def _check_constraints(v1: str) -> Tuple[bool, str]:
    ok = _has(_RE_CONSTRAINT, v1)
    hint = "Add at least 1 constraint/assumption (e.g., noisy OCR, variable format, latency, incomplete data)."
    return ok, hint


def _check_evaluation(v1: str) -> Tuple[bool, str]:
    ok = _has(_RE_EVAL, v1)
    hint = "Add at least 1 validation criterion (test, baseline, comparison, metric, field-by-field checks)."
    return ok, hint


def _check_decision(v1: str) -> Tuple[bool, str]:
    ok = _has(_RE_DECISION, v1)
    hint = "Add at least 1 design choice/alternative (e.g., rules vs model vs hybrid; RAG; agent; pipeline)."
    return ok, hint


def _check_not_over_procedural(v1: str) -> Tuple[bool, str]:
    ok = not _steppy(v1)
    hint = "Your V1 looks like a detailed procedure; compress it into a short spec (what/why/how to validate)."
    return ok, hint


def build_global_checks(v1: str, *, mission_ctx: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    ok, hint = _check_min_length(v1)
    checks.append({"label": "Minimum length", "passed": ok, "hint": hint})

    ok, hint = _check_structure(v1)
    checks.append({"label": "Structure (bullets or `key: value`)", "passed": ok, "hint": hint})

    ok, hint = _check_constraints(v1)
    checks.append({"label": "At least 1 constraint / assumption", "passed": ok, "hint": hint})

    ok, hint = _check_evaluation(v1)
    checks.append({"label": "At least 1 evaluation / validation criterion", "passed": ok, "hint": hint})

    ok, hint = _check_decision(v1)
    checks.append({"label": "At least 1 design choice / alternative", "passed": ok, "hint": hint})

    ok, hint = _check_not_over_procedural(v1)
    checks.append({"label": "Not a long step-by-step procedure", "passed": ok, "hint": hint})

    # Optional placeholder for display consistency
    qs = _mission_questions(mission_ctx)
    if qs:
        checks.append(
            {
                "label": "Coverage of mission questions",
                "passed": True,
                "hint": "Coverage is evaluated per question (see below).",
                "meta": {"kind": "coverage_placeholder", "soft": True},
            }
        )

    return checks


# ==========================================================
# Mission-adaptive rubric checks (AI Basics)
# ==========================================================

_RE_EXAMPLE = re.compile(r"\b(for example|example|e\.g\.)\b", re.I)
_RE_JUSTIFY = re.compile(r"\b(because|since|so|therefore|why|due to)\b", re.I)


def _count_sentences(s: str) -> int:
    s = (s or "").strip()
    if not s:
        return 0
    parts = re.split(r"[.!?]+", s)
    return sum(1 for p in parts if p.strip())


def _count_examples(s: str) -> int:
    s = (s or "").strip()
    if not s:
        return 0
    hits = len(_RE_EXAMPLE.findall(s))
    bullet_lines = sum(1 for ln in s.splitlines() if re.match(r"^\s*[-•*]\s+\S+", ln))
    return max(hits, bullet_lines)


def _extract_int_after_keyword(text: str, keyword: str) -> Optional[int]:
    m = re.search(rf"(\d+)\s+{re.escape(keyword)}", text or "", re.I)
    return int(m.group(1)) if m else None


def _kw_pattern_from_must_include(item: str) -> Optional[re.Pattern]:
    """
    Best-effort mapping for AI Basics rubric phrases.
    If you later add YAML patterns (dict items with 'pattern'), this stays as fallback.
    """
    t = (item or "").lower()

    if "classification" in t and ("label" in t or "category" in t or "class" in t):
        return re.compile(r"\bclassification\b.*\b(label|category|class)\b", re.I)

    if "regression" in t and ("numeric" in t or "number" in t or "value" in t):
        return re.compile(r"\bregression\b.*\b(number|numeric|value)\b", re.I)

    if "threshold" in t:
        return re.compile(r"\bthreshold\b|\bdecision rule\b|\bcut[- ]?off\b", re.I)

    if "false positives" in t or "false negatives" in t or "fp" in t or "fn" in t:
        return re.compile(r"\bfalse positive\b|\bfalse negative\b|\bfp\b|\bfn\b", re.I)

    if "train" in t and "test" in t:
        return re.compile(r"\btrain\b.*\btest\b|\btest\b.*\btrain\b", re.I)

    # fallback: require 2 keywords
    kws = [
        w
        for w in re.findall(r"[a-zA-Z]{4,}", t)
        if w not in ("should", "would", "that", "this", "with", "without")
    ]
    if len(kws) >= 2:
        a, b = kws[0], kws[1]
        return re.compile(
            rf"\b{re.escape(a)}\b.*\b{re.escape(b)}\b|\b{re.escape(b)}\b.*\b{re.escape(a)}\b",
            re.I,
        )
    return None


def build_mission_checks(v1: str, mission_ctx: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Returns (checks, stats) where stats helps routing:
      - format_failed
      - must_missing
      - mistakes_hit
    """
    prob = mission_ctx.get("problematic") or {}
    rubric = prob.get("rubric") or {}
    expected = str(prob.get("expected_format") or "")

    musts = rubric.get("must_include") or []
    mistakes = rubric.get("common_mistakes") or []

    checks: List[Dict[str, Any]] = []
    stats = {"format_failed": 0, "must_missing": 0, "mistakes_hit": 0}

    # -------------------
    # Expected format (hard)
    # -------------------
    sent = _count_sentences(v1)
    ex = _count_examples(v1)

    exp_sent = _extract_int_after_keyword(expected, "sentences")
    if exp_sent is None:
        exp_sent = _extract_int_after_keyword(expected, "sentence")

    exp_ex = _extract_int_after_keyword(expected, "examples")
    if exp_ex is None:
        exp_ex = _extract_int_after_keyword(expected, "example")

    exp_counter = _extract_int_after_keyword(expected, "counter-example")
    if exp_counter is None:
        exp_counter = _extract_int_after_keyword(expected, "counter example")
    if exp_counter is None:
        exp_counter = _extract_int_after_keyword(expected, "counter")

    if exp_sent is not None:
        ok = sent >= exp_sent
        checks.append(
            {
                "label": f"[Mission] Expected sentences ≥ {exp_sent}",
                "passed": ok,
                "hint": f"Your text has ~{sent} sentences. Aim for {exp_sent}.",
                "meta": {"kind": "mission_format", "hard": True},
            }
        )
        if not ok:
            stats["format_failed"] += 1

    if exp_ex is not None:
        ok = ex >= exp_ex
        checks.append(
            {
                "label": f"[Mission] Expected examples ≥ {exp_ex}",
                "passed": ok,
                "hint": f"Add explicit examples (e.g., 'for example ...'). Current ≈ {ex}.",
                "meta": {"kind": "mission_format", "hard": True},
            }
        )
        if not ok:
            stats["format_failed"] += 1

    # If expected_format mentions justification, require a justification token
    if "justification" in expected.lower() or "justify" in expected.lower() or "mini-justification" in expected.lower():
        ok = bool(_RE_JUSTIFY.search(v1))
        checks.append(
            {
                "label": "[Mission] Justification present (because/since/so...)",
                "passed": ok,
                "hint": "Add a mini-justification: 3–8 words (e.g., 'because the output is a number').",
                "meta": {"kind": "mission_format", "hard": True},
            }
        )
        if not ok:
            stats["format_failed"] += 1

    # Counter-example: best-effort
    if exp_counter is not None and exp_counter > 0:
        rx_counter = re.compile(
            r"\bcounter[- ]?example\b|\bnot\b.*\b(regression|classification)\b|\bactually\b.*\bcategory\b",
            re.I,
        )
        ok = bool(rx_counter.search(v1))
        checks.append(
            {
                "label": "[Mission] Includes a counter-example",
                "passed": ok,
                "hint": "Add 1 counter-example: a case that looks OK but is wrong, and explain why.",
                "meta": {"kind": "mission_format", "hard": True},
            }
        )
        if not ok:
            stats["format_failed"] += 1

    # -------------------
    # Must include (hard)
    # Supports either:
    #  - str items (heuristic regex)
    #  - dict items: {"label": "...", "pattern": "..."}
    # -------------------
    for it in musts:
        if isinstance(it, dict):
            label = str(it.get("label") or it.get("name") or "must_include").strip()
            pat = str(it.get("pattern") or "").strip()
            if not pat:
                continue
            rx = re.compile(pat, re.I)
            ok = bool(rx.search(v1))
            checks.append(
                {
                    "label": f"[Rubric] {label}",
                    "passed": ok,
                    "hint": "Make this point explicit in your own words.",
                    "meta": {"kind": "rubric_must", "hard": True},
                }
            )
            if not ok:
                stats["must_missing"] += 1
            continue

        if isinstance(it, str):
            rx = _kw_pattern_from_must_include(it)
            if not rx:
                continue
            ok = bool(rx.search(v1))
            checks.append(
                {
                    "label": f"[Rubric] {it}",
                    "passed": ok,
                    "hint": "Make this point explicit in your own words.",
                    "meta": {"kind": "rubric_must", "hard": True},
                }
            )
            if not ok:
                stats["must_missing"] += 1

    # -------------------
    # Common mistakes (anti-pattern) (hard)
    # Supports either:
    #  - str items
    #  - dict items: {"label": "...", "pattern": "..."}
    # -------------------
    for ms in mistakes:
        if isinstance(ms, dict):
            label = str(ms.get("label") or ms.get("name") or "common_mistake").strip()
            pat = str(ms.get("pattern") or "").strip()
            if not pat:
                continue
            rx = re.compile(pat, re.I)
            hit = bool(rx.search(v1))
            checks.append(
                {
                    "label": f"[Avoid] {label}",
                    "passed": not hit,
                    "hint": "Avoid this confusion (rephrase / correct it).",
                    "meta": {"kind": "rubric_mistake", "hard": True},
                }
            )
            if hit:
                stats["mistakes_hit"] += 1
            continue

        if isinstance(ms, str):
            sig = ms.strip()
            if len(sig) < 8:
                continue
            rx = re.compile(re.escape(sig[:45]), re.I)
            hit = bool(rx.search(v1))
            checks.append(
                {
                    "label": f"[Avoid] {ms}",
                    "passed": not hit,
                    "hint": "Avoid this confusion (rephrase / correct it).",
                    "meta": {"kind": "rubric_mistake", "hard": True},
                }
            )
            if hit:
                stats["mistakes_hit"] += 1

    return checks, stats


# ==========================================================
# Per-question checks (if mission_ctx exists)
# ==========================================================

def _per_question_checks(answer: str) -> Dict[str, Any]:
    a = (answer or "").strip()
    if not a:
        return {
            "answered": False,
            "min_length": False,
            "concrete": False,
            "testable": False,
            "notes": "Empty answer.",
        }

    wc = _word_count(a)
    min_len = wc >= 6 or len(a) >= 40
    concrete = _has(_RE_CONCRETE, a) or wc >= 14
    testable = _has(_RE_EVAL, a) or _has(_RE_KEYVAL, a)

    notes_parts: List[str] = []
    if not min_len:
        notes_parts.append("Too short.")
    if not concrete:
        notes_parts.append("Missing a concrete detail (example/number/constraint).")
    if not testable:
        notes_parts.append("Missing something verifiable (criterion/test/baseline).")

    return {
        "answered": True,
        "min_length": bool(min_len),
        "concrete": bool(concrete),
        "testable": bool(testable),
        "notes": " ".join(notes_parts).strip() or "OK.",
    }


def evaluate_questions(state: CoachState, mission_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    ui = dict(state.user_inputs or {})
    qs = _mission_questions(mission_ctx)
    items: List[Dict[str, Any]] = []

    answered_count = 0
    for q in qs:
        qid = str(q.get("id") or "").strip()
        qtext = str(q.get("q") or q.get("text") or "").strip()
        tags = q.get("tags") or []
        if not qid:
            continue

        ans = _answer_from_ui(ui, qid)
        checks = _per_question_checks(ans)

        if checks.get("answered"):
            answered_count += 1

        items.append(
            {
                "id": qid,
                "text": qtext[:180] + ("…" if len(qtext) > 180 else ""),
                "tags": tags if isinstance(tags, list) else [],
                "answer_preview": ans[:120] + ("…" if len(ans) > 120 else ""),
                "checks": checks,
            }
        )

    total = len(items)
    coverage = (answered_count / total) if total > 0 else 0.0
    coverage_ok = (coverage >= 0.6) if total > 0 else True

    return {
        "total_questions": total,
        "answered_questions": answered_count,
        "coverage": coverage,
        "coverage_ok": coverage_ok,
        "items": items,
    }


# ==========================================================
# Rendering
# ==========================================================

def _render_per_question_report(qrep: Dict[str, Any]) -> str:
    total = int(qrep.get("total_questions") or 0)
    if total <= 0:
        return ""

    answered = int(qrep.get("answered_questions") or 0)
    cov = float(qrep.get("coverage") or 0.0)
    cov_ok = bool(qrep.get("coverage_ok"))

    lines: List[str] = []
    lines.append("")
    lines.append("📌 **Per question (mission)**")
    lines.append(f"- Coverage: **{answered}/{total}** ({int(round(cov * 100))}%) — {'✅' if cov_ok else '⚠️'}")

    for it in (qrep.get("items") or []):
        qid = str(it.get("id") or "").strip()
        chk = (it.get("checks") or {}) if isinstance(it.get("checks"), dict) else {}
        answered_q = bool(chk.get("answered"))
        min_len = bool(chk.get("min_length"))
        concrete = bool(chk.get("concrete"))
        testable = bool(chk.get("testable"))
        notes = str(chk.get("notes") or "").strip()

        if not answered_q:
            status = "❌"
        elif min_len and concrete and testable:
            status = "✅"
        else:
            status = "⚠️"

        flags = []
        if answered_q:
            flags.append("len" if min_len else "len✗")
            flags.append("concrete" if concrete else "concrete✗")
            flags.append("test" if testable else "test✗")
        else:
            flags.append("empty")

        lines.append(f"- **{qid}**: {status} ({', '.join(flags)}) — {notes}")

    return "\n".join(lines)


def _render_baseline_report(
    *,
    sec_ok: bool,
    missing: List[str],
    min_len_ok: bool,
    too_long: bool,
    has_title: bool,
    decision: str,
    next_node: str,
    why: str,
) -> str:
    lines: List[str] = []
    lines.append(" **Gatekeeper (V1 baseline)**")
    lines.append(f"- Baseline sections: {'✅' if sec_ok else '❌'}" + (f" (missing: {', '.join(missing)})" if missing else ""))
    lines.append(f"- Length: {'✅' if min_len_ok else '❌'}")
    if too_long:
        lines.append("- Too long / too procedural: ⚠️")
    if has_title:
        lines.append("- Has baseline title: ✅")
    lines.append(f"**Verdict:** `{decision}` → `{next_node}`")
    if why:
        lines.append(f"*(why: {why})*")
    return "\n".join(lines)


def _render_global_checklist(global_checks: List[Dict[str, Any]], ok: bool) -> str:
    title = "### Gatekeeper checklist"
    summary = "✅ **PASS** — V1 looks usable." if ok else "⚠️ **NOT READY** — please fix the failed items."

    if not global_checks:
        return f"{title}\n\n{summary}\n\n*(no checks provided)*"

    lines: List[str] = []
    lines.append(title)
    lines.append("")
    lines.append(summary)
    lines.append("")
    lines.append("**Checks:**")

    for c in global_checks:
        if not isinstance(c, dict):
            continue
        label = str(c.get("label") or "").strip() or "Unnamed check"
        passed = bool(c.get("passed", False))
        hint = str(c.get("hint") or "").strip()

        meta = c.get("meta")
        meta = meta if isinstance(meta, dict) else {}
        soft = bool(meta.get("soft", False))

        icon = "✅" if passed else "❌"
        soft_tag = " *(soft)*" if soft else ""
        lines.append(f"- {icon} {label}{soft_tag}")
        if hint:
            lines.append(f"  - Hint: {hint}")

    hard_total = 0
    hard_failed = 0
    for c in global_checks:
        if not isinstance(c, dict):
            continue
        meta = c.get("meta")
        meta = meta if isinstance(meta, dict) else {}
        if bool(meta.get("soft", False)):
            continue
        hard_total += 1
        if not bool(c.get("passed", False)):
            hard_failed += 1

    lines.append("")
    lines.append(f"**Hard checks:** {hard_total - hard_failed}/{hard_total} passed")
    return "\n".join(lines).strip()


# ==========================================================
# State safety
# ==========================================================

def _ensure_state_containers(state: CoachState) -> None:
    try:
        if getattr(state, "chat", None) is None:
            state.chat = []
        else:
            state.chat = list(state.chat or [])
    except Exception:
        state.chat = []

    try:
        ui = getattr(state, "user_inputs", None)
        if ui is None or not isinstance(ui, dict):
            state.user_inputs = {}
        else:
            state.user_inputs = dict(ui)
    except Exception:
        state.user_inputs = {}


def _append_decision_safe(state: CoachState, item: DecisionLogItem) -> None:
    """Pydantic-safe append (no in-place mutation)."""
    cur = list(getattr(state, "decision_log", None) or [])
    try:
        state.decision_log = cur + [item]
    except Exception:
        # last resort
        state.decision_log = [item]

# ==========================================================
# Main node
# ==========================================================

from typing import Any, Dict, List
import operator
from typing_extensions import Annotated

def gatekeeper_v1_node(state: CoachState) -> Dict[str, Any]:
    """
    LangGraph-safe node:
    - returns ONLY updates (dict), not the full `state`
    - appends to list-like fields via reducer semantics (operator.add)
    - avoids concurrent update errors on LastValue channels
    """
    _ensure_state_containers(state)

    ui = dict(state.user_inputs or {})
    mission_ctx = _get_mission_ctx(state)
    reactivity = _mission_reactivity(mission_ctx)

    v1 = _extract_v1_from_state(state)
    v1_norm = _norm(v1)

    # Detect baseline mode (Option 1)
    v1_kind = str(ui.get("_v1_kind") or "").strip().lower()
    has_title = bool(_RE_BASELINE_TITLE.search(v1_norm))
    baseline_mode = (v1_kind == "shared_baseline") or has_title

    # ------------------------------
    # Baseline checks
    # ------------------------------
    sec_ok, missing = _baseline_sections_ok(v1_norm) if baseline_mode else (True, [])
    too_long = _too_long_or_procedural(v1_norm) if baseline_mode else False

    # ------------------------------
    # Checks (global + mission-adaptive)
    # ------------------------------
    global_checks = build_global_checks(v1_norm, mission_ctx=mission_ctx)

    mission_checks: List[Dict[str, Any]] = []
    mission_stats = {"format_failed": 0, "must_missing": 0, "mistakes_hit": 0}
    if mission_ctx and isinstance(mission_ctx, dict):
        mission_checks, mission_stats = build_mission_checks(v1_norm, mission_ctx)
        global_checks.extend(mission_checks)

    # Baseline mode: treat domain rubric checks as soft (baseline is just a shared draft spec)
    if baseline_mode:
        for c in global_checks:
            if not isinstance(c, dict):
                continue
            meta = c.get("meta")
            meta = meta if isinstance(meta, dict) else {}
            # soften constraint/eval/decision + mission rubric checks
            soft_labels = {
                "At least 1 constraint / assumption",
                "At least 1 evaluation / validation criterion",
                "At least 1 design choice / alternative",
            }
            if str(c.get("label") or "").strip() in soft_labels or meta.get("kind") in (
                "mission_format",
                "rubric_must",
                "rubric_mistake",
                "coverage_placeholder",
            ):
                c["passed"] = True
                meta["soft"] = True
                c["meta"] = meta

    # ------------------------------
    # Mission per-question report (informative)
    # ------------------------------
    qrep = evaluate_questions(state, mission_ctx) if mission_ctx else {
        "total_questions": 0,
        "answered_questions": 0,
        "coverage": 0.0,
        "coverage_ok": True,
        "items": [],
    }

    # ------------------------------
    # Routing decision
    # ------------------------------
    min_len_ok, _ = _check_min_length(v1_norm)

    def _hard_failed(checks: List[Dict[str, Any]]) -> bool:
        for c in checks:
            if not isinstance(c, dict):
                continue
            meta = c.get("meta")
            meta = meta if isinstance(meta, dict) else {}
            if bool(meta.get("soft", False)):
                continue
            if not bool(c.get("passed", False)):
                return True
        return False

    if baseline_mode:
        if (not min_len_ok) or (not sec_ok):
            decision, next_node = "builder", "v1_builder"
            why = f"Baseline is incomplete: missing={missing}."
        elif too_long:
            decision, next_node = "critic", "v1_critic"
            why = "Baseline looks like a full solution/procedure (too long / too procedural)."
        else:
            decision, next_node = "approve", "finalize"
            why = "Baseline format is OK (usable)."
    else:
        # Use mission reactivity as a hint, but enforce hard failures
        if not min_len_ok:
            decision, next_node = "builder", "v1_builder"
            why = "V1 is too short / not usable yet."
        else:
            hard_fail = _hard_failed(global_checks)

            # Make routing more meaningful for AI Basics:
            # - mistakes_hit => likely confusion => critic
            # - must_missing or format_failed => incomplete => builder
            if mission_stats.get("mistakes_hit", 0) > 0:
                decision = "critic"
                next_node = "v1_critic"
                why = "Rubric anti-pattern detected (likely confusion)."
            elif mission_stats.get("must_missing", 0) > 0 or mission_stats.get("format_failed", 0) > 0:
                decision = "builder"
                next_node = "v1_builder"
                why = "Rubric key points / expected format are missing."
            elif hard_fail:
                decision = "critic"
                next_node = "v1_critic"
                why = "V1 is missing key elements (see checklist)."
            else:
                decision = "approve"
                next_node = "finalize"
                why = "V1 is usable."

            # Optional: map YAML reactivity labels if present
            if decision == "builder" and reactivity.get("if_missing_key_point") == "critic":
                decision, next_node = "critic", "v1_critic"
            if decision == "approve" and reactivity.get("if_ok") == "builder":
                decision, next_node = "approve", "finalize"

    # ------------------------------
    # Render
    # ------------------------------
    if baseline_mode:
        msg = _render_baseline_report(
            sec_ok=sec_ok,
            missing=missing,
            min_len_ok=min_len_ok,
            too_long=too_long,
            has_title=has_title,
            decision=decision,
            next_node=next_node,
            why=why,
        )
    else:
        msg = _render_global_checklist(global_checks, ok=(decision == "approve"))
        msg += f"\n\n**Routing:** {decision} → `{next_node}`\n\n*(why: {why})*"

    msg_q = _render_per_question_report(qrep)
    if msg_q:
        msg = msg + "\n" + msg_q

    # Chat turn as delta (append-only)
    turn = ChatTurn(
        role="assistant",
        content=msg,
        tags=["gatekeeper", "v1"] + (["baseline"] if baseline_mode else []),
    )

    # ------------------------------
    # Persist in user_inputs (LastValue ok: single writer for user_inputs in this node)
    # ------------------------------
    ui["_gatekeeper_next"] = next_node
    ui["_gatekeeper"] = {
        "decision": decision,
        "next_node": next_node,
        "why": why,
        "baseline_mode": baseline_mode,
        "baseline": {
            "sections_ok": bool(sec_ok),
            "missing": list(missing),
            "too_long_or_procedural": bool(too_long),
            "has_title": bool(has_title),
        } if baseline_mode else {},
        "global_checks": global_checks,
        "mission_stats": dict(mission_stats),
    }

    ui["_gate_v1_ok"] = (decision == "approve")
    ui["_gate_v1_checks"] = global_checks
    ui["_gate_v1_questions"] = qrep
    ui["_gate_v1_summary"] = {
        "ok": (decision == "approve"),
        "decision": decision,
        "next_node": next_node,
        "why": why,
    }

    # Decision log item as delta (append-only)
    dlog = DecisionLogItem(
        actor="system",
        decision=f"Gatekeeper => {decision}",
        justification=why,
        related_gate_ids=[],
    )

    # ------------------------------
    # Return ONLY updates (critical for LangGraph concurrency)
    # ------------------------------
    return {
        "chat": [turn],              # requires chat field to be Annotated[..., operator.add]
        "user_inputs": ui,           # last-value (single write from this node)
        "decision_log": [dlog],      # requires decision_log to be Annotated[..., operator.add]
    }

# ==========================================================
# Router helper: read gatekeeper decision robustly
# ==========================================================

def _get_gatekeeper_next(state: CoachState) -> str:
    """
    Returns one of: "finalize" | "v1_critic" | "v1_builder"
    """
    _ensure_state_containers(state)
    ui = dict(state.user_inputs or {})

    summ = ui.get("_gate_v1_summary")
    if isinstance(summ, dict):
        ok = bool(summ.get("ok", False))
        nxt = str(summ.get("next_node") or "").strip().lower()
        if nxt in ("finalize", "v1_critic", "v1_builder"):
            return nxt
        return "finalize" if ok else "v1_builder"

    if isinstance(ui.get("_gate_v1_ok"), bool):
        return "finalize" if bool(ui["_gate_v1_ok"]) else "v1_builder"

    nxt_raw = ui.get("_gatekeeper_next")
    if isinstance(nxt_raw, str) and nxt_raw.strip():
        nxt = nxt_raw.strip().lower()
        if nxt in ("finalize", "v1_critic", "v1_builder"):
            return nxt

    gk = ui.get("_gatekeeper")
    if isinstance(gk, dict):
        nxt = str(gk.get("next_node") or "").strip().lower()
        if nxt in ("finalize", "v1_critic", "v1_builder"):
            return nxt
        decision = str(gk.get("decision") or gk.get("verdict") or "").strip().lower()
        if decision in ("approve", "approved", "ok", "pass", "passed"):
            return "finalize"
        if decision in ("critic", "needs_critique"):
            return "v1_critic"
        if decision in ("builder", "revise", "needs_rewrite"):
            return "v1_builder"

    sr = str(getattr(state, "stop_reason", "") or "").strip().lower()
    if sr in ("approve_v1", "v1_ok", "v1_approve"):
        return "finalize"
    if sr in ("v1_builder", "needs_rewrite", "revise_v1"):
        return "v1_builder"
    if sr in ("v1_critic", "needs_critique"):
        return "v1_critic"

    return "v1_builder"
