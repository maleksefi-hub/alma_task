# app/agents/decider.py
from __future__ import annotations

from typing import Any, Dict, Optional
import json
import re

from app.llm.text import llm_text
_DECIDER_SYSTEM = """\
You are a pedagogical reviewer for a beginner AI student.
Your job: choose ONE action for THIS ONE QUESTION and THIS ONE ANSWER:

- "approve": the answer is correct AND sufficiently specific for the level.
- "critic": the answer is partially correct OR too vague OR missing key details; the student can improve by revising.
- "builder": the answer is empty/IDK/confused OR off-topic; the student needs clarification, scaffolding, or a guiding question BEFORE revising.

⚠️ CRITICAL INSTRUCTION: You MUST output ONLY a valid JSON object.
⚠️ DO NOT output any text before or after the JSON.
⚠️ DO NOT output questions, explanations, or natural language.
⚠️ The FIRST character MUST be '{' and the LAST character MUST be '}'.
⚠️ Your entire response must be parseable by json.loads().

Rules:
1) Stay strictly on the given question (no topic switching).

2) Decide based on a 0–3 rubric:
   - relevance: Does the answer address the question?
   - correctness: Is it conceptually correct?
   - specificity: Is it concrete (not generic)?
   - testability: Could it be checked / applied (example, criterion, variable, assumption)?
3) Interpret "builder" as: the best next move is to ask for missing context, clarify terms, or request a minimal example.
4) Interpret "critic" as: the student is on track but needs a targeted correction/improvement.
5) Provide one-sentence "why" focusing on the MAIN blocking reason.
6) Extra rule:
   - If the question asks for N examples/items and the answer provides fewer than N, you MUST choose "critic" (not approve).

Collaboration rule (important):
- If you choose "approve", you SHOULD help the student grow WITHOUT blocking them:
  - Add an OPTIONAL "bonus_question" (one short reflective question ending with '?') that pushes transfer/test/edge-case thinking.
  - Add an OPTIONAL "next_improvement" (one sentence) describing how to make the answer even stronger.
- If decision is NOT "approve", you MUST NOT include bonus_question/next_improvement (or leave them empty).

Example 1
QUESTION: When can accuracy be misleading?
ANSWER: "When classes are imbalanced; predicting the majority class looks good."
OUTPUT:
{
  "decision": "approve",
  "confidence": 0.82,
  "why": "It correctly points to class imbalance making accuracy look deceptively high.",
  "rubric": {"relevance": 3, "correctness": 3, "specificity": 2, "testability": 2},
  "student_state": "ok",
  "severity": "low",
  "bonus_question": "What simple check would you run to detect this issue in a dataset?",
  "next_improvement": "Add one concrete example with class ratios to make it more testable."
}

Example 2
QUESTION: Prefer precision or recall if you don't want to miss spam? Why?
ANSWER: "Recall I think, because spam is important."
OUTPUT:
{
  "decision": "critic",
  "confidence": 0.64,
  "why": "The choice is likely right but the justification is vague and not tied to false negatives.",
  "rubric": {"relevance": 3, "correctness": 2, "specificity": 1, "testability": 1},
  "student_state": "vague",
  "severity": "medium"
}

Example 3
QUESTION: Define classification in one sentence.
ANSWER: "jsp"
OUTPUT:
{
  "decision": "builder",
  "confidence": 0.90,
  "why": "The answer is empty/IDK so the student needs scaffolding before revising.",
  "rubric": {"relevance": 0, "correctness": 0, "specificity": 0, "testability": 0},
  "student_state": "confused",
  "severity": "high"
}

Output STRICT JSON only (no markdown, no extra text, no natural language):
{
  "decision": "approve|critic|builder",
  "confidence": 0.0-1.0,
  "why": "1 sentence",
  "rubric": {
    "relevance": 0-3,
    "correctness": 0-3,
    "specificity": 0-3,
    "testability": 0-3
  },
  "student_state": "ok|vague|incomplete|confused|off_topic",
  "severity": "low|medium|high",

  // Optional fields (ONLY if decision="approve"):
  // "bonus_question": "one short reflective question ending with ?"
  // "next_improvement": "one sentence about how to make it even stronger"
}

REMEMBER: Your response must be PURE JSON, not French, not English prose, not questions. Just JSON.
"""
_DECISIONS = {"approve", "critic", "builder"}
_STATES = {"ok", "vague", "incomplete", "confused", "off_topic"}
_SEVERITIES = {"low", "medium", "high"}
_RUBRIC_KEYS = ("relevance", "correctness", "specificity", "testability")


def _strip_code_fences(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    s = re.sub(r"^\s*```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def _extract_first_balanced_braces(s: str) -> Optional[str]:
    if not s:
        return None
    s = s.strip()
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


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = _strip_code_fences(text)

    # Strict boundary check (matches prompt constraint)
    ss = s.strip()
    if ss and ss[0] == "{" and ss[-1] == "}":
        try:
            obj = json.loads(ss)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass

    block = _extract_first_balanced_braces(s)
    if block:
        try:
            obj = json.loads(_strip_code_fences(block))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(_strip_code_fences(m.group(0)))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _is_schema_ok(d: Dict[str, Any]) -> bool:
    if not isinstance(d, dict) or not d:
        return False

    # required keys (STRICT)
    required = ("decision", "confidence", "why", "rubric", "student_state", "severity")
    for k in required:
        if k not in d:
            return False

    dec = str(d.get("decision") or "").strip().lower()
    if dec not in _DECISIONS:
        return False

    why = d.get("why")
    if not isinstance(why, str) or not why.strip():
        return False

    try:
        conf = float(d.get("confidence"))
        if conf < 0.0 or conf > 1.0:
            return False
    except Exception:
        return False

    rub = d.get("rubric")
    if not isinstance(rub, dict):
        return False
    for k in _RUBRIC_KEYS:
        if k not in rub:
            return False
        try:
            iv = int(float(rub.get(k)))
            if iv < 0 or iv > 3:
                return False
        except Exception:
            return False

    st = str(d.get("student_state") or "").strip().lower()
    if st not in _STATES:
        return False

    sev = str(d.get("severity") or "").strip().lower()
    if sev not in _SEVERITIES:
        return False

    # Optional approve-only fields
    bonus = d.get("bonus_question", None)
    nxt = d.get("next_improvement", None)

    if bonus is not None:
        if not isinstance(bonus, str):
            return False
        b = bonus.strip()
        # allow empty string, but non-empty must end with '?'
        if b and not b.endswith("?"):
            return False
        # if not approve, it must be empty
        if dec != "approve" and b:
            return False

    if nxt is not None:
        if not isinstance(nxt, str):
            return False
        n = nxt.strip()
        if dec != "approve" and n:
            return False

    return True

def decide_review(
    *,
    llm: Any,
    mission_ctx: Dict[str, Any],
    qid: str,
    question_text: str,
    student_answer: str,
) -> Dict[str, Any]:
    
    print(f"\n{'🔍'*40}")
    print(f"🔍 DECIDER - qid: {qid}")
    print(f"{'🔍'*40}")
    print(f"📝 QUESTION: {question_text[:100]}...")
    print(f"💬 ANSWER: {student_answer[:100]}...")
    
    base_ctx = (
        "MISSION:\n"
        f"- title={mission_ctx.get('title','')}\n"
        f"- level={mission_ctx.get('level','')}\n"
        f"- problem={((mission_ctx.get('problematic') or {}).get('prompt') or '')}\n\n"
        "ACTIVE QUESTION:\n"
        f"- id={qid}\n"
        f"- text={question_text}\n\n"
        "STUDENT ANSWER:\n"
        f"{student_answer}\n"
    )

    def _ask(system_plus_ctx: str, attempt: int = 0) -> str:
        print(f"\n📤 ATTEMPT {attempt} - PROMPT SENT")
        raw = llm_text(llm, [{"role": "user", "content": system_plus_ctx}])
        print(f"\n📥 ATTEMPT {attempt} - RAW RESPONSE ({len(raw) if raw else 0} chars):")
        print("```")
        print(raw if raw else "(empty)")
        print("```")
        return "" if raw is None else str(raw)

    # 1) First attempt
    user_prompt = (
        _DECIDER_SYSTEM
        + "\n\n"
        + base_ctx
        + "\n\n"
        + "CRITICAL OUTPUT CONSTRAINTS:\n"
          "- Output ONLY one JSON object.\n"
          "- The FIRST character MUST be '{' and the LAST character MUST be '}'.\n"
          "- No explanations, no questions, no markdown.\n"
    )

    raw = _ask(user_prompt, attempt=1)

    # 2) Up to N repairs
    for attempt in range(3):
        print(f"\n🔧 REPAIR ATTEMPT {attempt+1}/3")
        
        data = _extract_json_obj(raw)
        print(f"   extracted: {data is not None}")
        
        if isinstance(data, dict):
            print(f"   keys: {list(data.keys())}")
            print(f"   schema_ok: {_is_schema_ok(data)}")
        
        if isinstance(data, dict) and _is_schema_ok(data):
            decision = str(data["decision"]).strip().lower()
            print(f" VALID JSON - decision: {decision}")

            # normalize rubric ints
            rubric = {k: int(float(data["rubric"][k])) for k in _RUBRIC_KEYS}

            # optional approve-only extras
            bonus_question = ""
            next_improvement = ""
            if decision == "approve":
                bq = data.get("bonus_question", "")
                ni = data.get("next_improvement", "")
                bonus_question = ("" if bq is None else str(bq)).strip()
                next_improvement = ("" if ni is None else str(ni)).strip()
                if bonus_question and not bonus_question.endswith("?"):
                    bonus_question = ""

            out = {
                "decision": decision,
                "confidence": float(data["confidence"]),
                "why": str(data["why"]).strip(),
                "rubric": rubric,
                "student_state": str(data["student_state"]).strip().lower(),
                "severity": str(data["severity"]).strip().lower(),
                "bonus_question": bonus_question,
                "next_improvement": next_improvement,
            }
            
            print(f"\n✅ FINAL OUTPUT:")
            print(json.dumps(out, indent=2, ensure_ascii=False))
            print(f"{'🔍'*40}\n")
            
            # ✅ IMPORTANT: RETOURNER LE RÉSULTAT !
            return out

        repair_prompt = f"""
You MUST output STRICT JSON that matches this schema EXACTLY:

{{
  "decision": "approve|critic|builder",
  "confidence": 0.0-1.0,
  "why": "1 sentence",
  "rubric": {{
    "relevance": 0-3,
    "correctness": 0-3,
    "specificity": 0-3,
    "testability": 0-3
  }},
  "student_state": "ok|vague|incomplete|confused|off_topic",
  "severity": "low|medium|high"
}}

Rules:
- If decision="approve": you MAY include "bonus_question" and "next_improvement"
- If decision!="approve": DO NOT include them

Do NOT change the intent.
Do NOT output markdown.
Do NOT output anything outside the JSON.

CONTEXT:
{base_ctx}

PREVIOUS OUTPUT (INVALID):
{raw}
""".strip()

        raw = _ask(repair_prompt, attempt=attempt+2)

    print(f"\n💥 ALL ATTEMPTS FAILED")
    print(f"Last raw: {raw[:500]}")
    print(f"{'🔍'*40}\n")
    
    # Fallback: retourner une valeur par défaut plutôt que de crasher
    return {
        "decision": "builder",
        "confidence": 0.8,
        "why": "Unable to parse LLM response, defaulting to builder",
        "rubric": {"relevance": 0, "correctness": 0, "specificity": 0, "testability": 0},
        "student_state": "confused",
        "severity": "high",
        "bonus_question": "",
        "next_improvement": ""
    }