# streamlit_app.py
from __future__ import annotations
from datetime import datetime
import json
import re
import html
from typing import Any, Dict, List, Optional
import streamlit as st
import streamlit.components.v1 as components  # render HTML safely
from dotenv import load_dotenv
load_dotenv()
from app.state import CoachState, state_to_output_json, ChatTurn
from app.agents.graph import graph
from app.missions.loader import load_library, list_tracks, list_families, list_missions


# ==========================================================
#  Cached library + mission index (perf)
# ==========================================================
@st.cache_resource
def _get_lib():
    return load_library("app/missions/library.yaml")


@st.cache_resource
def _mission_index() -> Dict[str, Any]:
    lib = _get_lib()
    idx: Dict[str, Any] = {}
    for tr in list_tracks(lib):
        for fam in list_families(lib, tr.id):
            for m in list_missions(lib, tr.id, fam.id):
                idx[m.id] = m
    return idx


LIB = _get_lib()


# ==========================================================
# UI strings
# ==========================================================
def _t(key: str) -> str:
    STR = {
        "app_title": "ALMA — AI Missions",
        "sidebar_title": "ALMA — AI Missions",
        "reset_full": "🔄 Full reset",
        "mode_caption": "Coach mode (during Coach step)",
        "mode_label": "Mode",
        "actions_caption": "Actions",
        "suggestions": "✨ Suggestions",
        "export_json": "📦 Export JSON",
        "download_json": "⬇️ Download JSON",
        "show_debug": "Show debug JSON",
        "chat_caption": "Chat",
        "chat_height": "Chat height",
        "step": "Step",
        "mission": "Mission",
        "revise": "Revise (critic)",
        "graph_changed": "🧪 Graph changed",
        "pick_title": "1) Pick a mission (AI library)",
        "track": "Track",
        "family": "Sub-family",
        "level": "Level",
        "domain": "Domain",
        "start": "Start",
        "no_tracks": "No track found in the YAML library.",
        "no_families": "No sub-family for this track.",
        "no_missions": "No mission in this sub-family.",
        "results_fallback": "📌 Coach output (fallback)",
        "brief_title": "2) Mission brief",
        "story": "Story",
        "problematic": "Problem / Context",
        "questions": "Questions (to answer in V1 — one by one)",
        "data_available": "Available data",
        "constraints": "Constraints",
        "to_v1": "➡️ Answer in V1 (sequential)",
        "v1_title": "3) V1 — Answer question by question",
        "v1_caption": "One question at a time → Submit → the graph decides (agents) → next.",
        "no_structured_q": "This mission has no structured questions. (free-text fallback)",
        "v1_free_text": "Your V1 (free text)",
        "send_v1": "✅ Submit V1",
        "back_to_brief": "⬅️ Back to brief",
        "question": "Question",
        "your_answer": "Your answer",
        "answer_placeholder": "Short, precise answer (1–6 lines).",
        "prev": "⬅️ Previous",
        "submit": "✅ Submit",
        "next": "➡️ Next",
        "compile_v1": "🏁 Compile V1",
        "preview_v1": "👀 V1 preview (auto)",
        "coach_feedback_last": "Assistant feedback (last submission)",
        "v1_results_title": "📌 V1 Results (per-question analysis)",
        "your_answer_label": "Your answer",
        "strengths": "Strengths",
        "improve": "Needs improvement",
        "followups": "Next questions (improvement)",
        "brainstorm": "Brainstorm (ideas)",
        "next_questions": "➡️ Next questions (priority)",
        "review_v1_title": " V1 Review (result)",
        "coach_title": "4) Coach — Questions & Critique",
        "coach_caption": "Chat is on the right. You can force builder/critic.",
        "builder": "🧩 Builder",
        "critic": "🧠 Critic",
        "to_v2": "➡️ Go to V2",
        "chat_title": "💬 Chat (tabs)",
        "chat_hint": "Use Help (V1) for the current question. Use Coach for general coaching. Commands: /builder, /critic.",
        "chat_input": "Reply here… (/builder, /critic)",
        "user": "user",
        "assistant": "assistant",
        "v2_title": "5) V2 — Rewrite after coaching",
        "v2_caption": "Rewrite a stronger, clearer, well-structured version.",
        "v1_reminder": "V1 (reminder)",
        "your_v2": "Your V2",
        "v2_placeholder": "Problem → Target → Data → Baseline → Metrics → Validation → Risks → 3-year plan",
        "save_v2": "✅ Save V2",
        "compare": "📊 Compare V1 vs V2",
        "compare_title": "6) Compare V1 vs V2",
        "no_compare": "No comparison yet.",
        "score_tags_v1": "V1 tag score",
        "score_tags_v2": "V2 tag score",
        "verdict": "Verdict",
        "checklist_tags": "Checklist (expected tags)",
        "improvements": "Improvements (new in V2): ",
        "regressions": "Regressions (lost in V2): ",
        "restart": "🏁 Start a new mission",
        # Tabs
        "tab_help": "Help with mission",
        "tab_coach": "Collaborative learning chat",
        "v1_help_header": "You are working on the current V1 question:",
        "v1_help_hint": "Ask for examples, counter-examples, clarification, or a checklist (I won't move to the next question).",
        "coach_chat_hint": "General coaching chat (does not affect V1 navigation). You can type /builder, /critic.",
    }
    return STR.get(key, key)


# ==========================================================
#  CSS polish
# ==========================================================
def _inject_css() -> None:
    st.markdown(
        """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1300px; }
h1 { margin-bottom: 0.25rem; }
h2, h3 { margin-top: 0.8rem; }
[data-testid="stContainer"] { border-radius: 14px; }
.stButton > button { border-radius: 12px !important; padding: 0.55rem 0.9rem !important; }
textarea { border-radius: 12px !important; }
[data-testid="stChatMessage"] { border-radius: 14px; padding: 0.2rem 0.2rem; }
details { border-radius: 14px; }
.stCaption { opacity: 0.85; }
</style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================
# Helpers: clear sticky widget keys (Streamlit text_area)
# ==========================================================
def _clear_v1_widget_keys() -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith("v1_widget_ans_"):
            st.session_state.pop(k, None)


# ==========================================================
# Session init
# ==========================================================
def _init_state() -> None:
    if "state" not in st.session_state:
        st.session_state.state = CoachState()
        if getattr(st.session_state.state, "chat", None) is None:
            st.session_state.state.chat = []

    if "last" not in st.session_state:
        st.session_state.last = None

    # UI state machine
    st.session_state.setdefault("_mission_id", None)
    st.session_state.setdefault("_step", "pick")  # pick -> brief -> v1 -> coach -> v2 -> compare
    st.session_state.setdefault("_v1_text", "")
    st.session_state.setdefault("_v2_text", "")
    st.session_state.setdefault("_compare", None)

    # V1 sequential
    st.session_state.setdefault("_v1_answers", {})
    st.session_state.setdefault("_qid_list", [])
    st.session_state.setdefault("_qid_index", 0)
    st.session_state.setdefault("_qid_verdict", {})
    st.session_state.setdefault("_last_q_review_delta", [])

    # Library picker
    st.session_state.setdefault("_track_id", None)
    st.session_state.setdefault("_family_id", None)

    # UI helpers
    st.session_state.setdefault("_ui_show_debug", False)
    st.session_state.setdefault("_chat_height", 620)
    st.session_state.setdefault("_last_graph_changed", None)
    st.session_state.setdefault("_v1_delta_messages", [])

    # Coach draft + visibility rules
    st.session_state.setdefault("coach_draft", "")
    st.session_state.setdefault("_clear_coach_draft", False)
    st.session_state.setdefault("_coach_show_draft", False)
    st.session_state.setdefault("_chat_active_channel", "coach")  # "v1_help" | "coach"
    st.session_state.setdefault("_coach_show_suggestions", False)


# ==========================================================
# Normalization (compatible with your graph)
# ==========================================================
def _normalize_inputs(state: CoachState) -> None:
    ui = dict(state.user_inputs or {})

    s = ui.get("stakeholders")
    if isinstance(s, str):
        ui["stakeholders"] = [x.strip() for x in s.split(",") if x.strip()]

    er = ui.get("ethics_risks")
    if isinstance(er, str):
        raw = er.replace(";", "\n")
        ui["ethics_risks"] = [x.strip() for x in raw.split("\n") if x.strip()]

    state.user_inputs = ui


def _last_user_idx(state: Any) -> int:
    chat = getattr(state, "chat", None) or []
    for i in range(len(chat) - 1, -1, -1):
        if getattr(chat[i], "role", None) == "user":
            return i
    return -1


def _invoke_sig(state: Any) -> str:
    """
    Stable signature of a UI "event" to make invokes idempotent.
    - chat: based on the last user message
    - evaluate/review_v1: based on qid + answer + eval_kind
    - suggest/select/force_*: based on ui_action + parameters
    """
    ui = dict(getattr(state, "user_inputs", None) or {})
    action = (getattr(state, "ui_action", None) or "").strip()

    # --- last user idx + content (stable) ---
    chat = getattr(state, "chat", None) or []
    last_user_idx = -1
    last_user_txt = ""
    for i in range(len(chat) - 1, -1, -1):
        if getattr(chat[i], "role", None) == "user":
            last_user_idx = i
            last_user_txt = (getattr(chat[i], "content", "") or "").strip()
            break

    # --- evaluate signature (V1 submit) ---
    qid = (ui.get("_active_qid") or "").strip()
    eval_kind = (ui.get("_eval_kind") or "").strip()

    # current answer (either in ui[qid] or in _v1_answers)
    ans = ""
    if qid:
        ans = (ui.get(qid) or "").strip()
        if not ans:
            va = (ui.get("_v1_answers") or {})
            if isinstance(va, dict):
                ans = (va.get(qid) or "").strip()

    # --- selected (RAG rewrite etc.) ---
    sel_field = (getattr(state, "selected_field", None) or "")
    sel_value = str(getattr(state, "selected_value", None) or "")

    # Build a compact signature
    if action == "chat":
        return f"chat|u{last_user_idx}|{hash(last_user_txt)}"
    if action in ("evaluate", "review_v1"):
        return f"{action}|{eval_kind}|{qid}|{hash(ans)}|u{last_user_idx}"
    if action == "select":
        return f"select|{sel_field}|{hash(sel_value)}"
    if action in ("suggest", "force_builder", "force_critic"):
        return f"{action}|u{last_user_idx}"
    return f"{action}|u{last_user_idx}"


def _invoke_and_store() -> None:
    _normalize_inputs(st.session_state.state)

    state = st.session_state.state
    ui = dict(state.user_inputs or {})

    sig = _invoke_sig(state)
    last_sig = (ui.get("_last_invoke_sig") or "").strip()

    if sig and sig == last_sig:
        return  # rerun => same event => do not re-run the graph

    ui["_last_invoke_sig"] = sig
    state.user_inputs = ui
    st.session_state.state = state

    # --- your current code ---
    try:
        before = st.session_state.state.model_dump(mode="json")
    except Exception:
        before = state_to_output_json(st.session_state.state)

    out = graph.invoke(st.session_state.state)

    if isinstance(out, CoachState):
        st.session_state.state = out
    else:
        st.session_state.state = CoachState.model_validate(out)

    st.session_state.state.ui_action = "idle"

    try:
        after = st.session_state.state.model_dump(mode="json")
    except Exception:
        after = state_to_output_json(st.session_state.state)

    st.session_state["_last_graph_changed"] = (before != after)
    st.session_state.last = state_to_output_json(st.session_state.state)


def _run(action: str, *, selected_field: str | None = None, selected_value: Any = None) -> None:
    st.session_state.state.ui_action = action
    if action == "select":
        st.session_state.state.selected_field = selected_field
        st.session_state.state.selected_value = selected_value
    _invoke_and_store()


# ==========================================================
# Chat helpers
# ==========================================================
def _append_user_and_run(msg: str, action: str = "chat", *, channel: str | None = None) -> None:
    msg = (msg or "").strip()
    if not msg:
        return

    prev_len = len(st.session_state.state.chat or [])

    tags = [channel] if channel else []
    st.session_state.state.chat.append(ChatTurn(role="user", content=msg, tags=tags))

    ui = dict(st.session_state.state.user_inputs or {})
    if channel:
        ui["_chat_channel"] = channel
    st.session_state.state.user_inputs = ui

    st.session_state.state.ui_action = action
    _invoke_and_store()

    if channel:
        chat = list(st.session_state.state.chat or [])
        for i in range(min(len(chat), prev_len + 1), len(chat)):
            t = chat[i]
            if getattr(t, "role", "") == "assistant":
                old_tags = list(getattr(t, "tags", []) or [])
                if channel not in old_tags:
                    chat[i] = ChatTurn(role="assistant", content=t.content, tags=old_tags + [channel])
        st.session_state.state.chat = chat


def _append_assistant(msg: str, tags: Optional[List[str]] = None) -> None:
    msg = (msg or "").strip()
    if not msg:
        return
    t = tags or []
    if not t:
        t = ["coach"]
    st.session_state.state.chat.append(ChatTurn(role="assistant", content=msg, tags=t))


def _safe_str(x: Any, max_len: int = 2500) -> str:
    s = "" if x is None else str(x)
    s = s.strip()
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def _get_suggestions_from_state(state: CoachState) -> List[Any]:
    sugs = getattr(state, "suggestions", None)
    if isinstance(sugs, list) and sugs:
        return sugs

    ui = dict(state.user_inputs or {})
    sugs2 = ui.get("_suggestions")
    if isinstance(sugs2, list) and sugs2:
        return sugs2

    return []


# ==========================================================
# Mission helpers
# ==========================================================
def _get_problematic(m: Any) -> Dict[str, Any]:
    prob = getattr(m, "problematic", None)

    if isinstance(prob, dict):
        prompt = prob.get("prompt") or getattr(m, "question", None)
        qs = prob.get("questions") or []
        if isinstance(qs, list):
            return {"prompt": prompt, "questions": qs}

    if prob is not None:
        prompt = getattr(prob, "prompt", None) or getattr(m, "question", None)
        qs = getattr(prob, "questions", None) or []
        out_qs = []
        for q in qs:
            if isinstance(q, dict):
                out_qs.append(q)
            else:
                out_qs.append({"id": getattr(q, "id", None), "q": getattr(q, "q", str(q))})
        return {"prompt": prompt, "questions": out_qs}

    return {"prompt": getattr(m, "question", None), "questions": []}


def _compile_v1_from_answers(m: Any, answers: Dict[str, str]) -> str:
    prob = _get_problematic(m)
    qs = prob.get("questions") or []

    lines: List[str] = []
    lines.append(f"## V1 — Q/A — {getattr(m, 'title', '')}".strip())
    prompt = (prob.get("prompt") or "").strip()
    if prompt:
        lines.append(f"**Problem:** {prompt}")

    if not qs:
        for k, v in (answers or {}).items():
            vv = (v or "").strip()
            if vv:
                lines.append(f"- **{k}**: {vv}")
        return "\n".join(lines).strip()

    for i, q in enumerate(qs, start=1):
        qid = str((q.get("id") or f"q{i}")).strip()
        qtext = (q.get("q") or "").strip()
        atext = (answers.get(qid) or "").strip()
        if not qtext:
            continue
        lines.append(f"\n### {i}) {qtext}")
        lines.append(atext if atext else "_(to fill)_")

    return "\n".join(lines).strip()


def _qid_list_from_mission(m: Any) -> List[str]:
    prob = _get_problematic(m)
    qs = prob.get("questions") or []
    out: List[str] = []
    for i, q in enumerate(qs, start=1):
        qid = str((q.get("id") or f"q{i}")).strip()
        out.append(qid)
    return out


def _get_active_qid(m: Any) -> str:
    ui = dict(st.session_state.state.user_inputs or {})
    qids = st.session_state.get("_qid_list") or _qid_list_from_mission(m)
    st.session_state["_qid_list"] = qids

    qid = str(ui.get("_active_qid") or "").strip()
    if qid and qid in qids:
        st.session_state["_qid_index"] = qids.index(qid)
        return qid

    idx = int(st.session_state.get("_qid_index", 0) or 0)
    if qids:
        idx = max(0, min(idx, len(qids) - 1))
        st.session_state["_qid_index"] = idx
        qid = qids[idx]
    else:
        qid = "q1"
        st.session_state["_qid_index"] = 0

    ui["_active_qid"] = qid
    st.session_state.state.user_inputs = ui
    return qid


def _set_active_qid(qid: str, m: Any) -> None:
    qids = st.session_state.get("_qid_list") or _qid_list_from_mission(m)
    st.session_state["_qid_list"] = qids
    if qid in qids:
        st.session_state["_qid_index"] = qids.index(qid)
    ui = dict(st.session_state.state.user_inputs or {})
    ui["_active_qid"] = qid
    st.session_state.state.user_inputs = ui
def _submit_active_answer(m: Any, answer_text: str, *, action: str = "evaluate") -> None:
    qid = _get_active_qid(m)
    
    # ✅ NETTOYER : Supprimer les messages des autres questions du chat
    if hasattr(st.session_state.state, 'chat') and st.session_state.state.chat:
        # Garder seulement les messages de la question courante + messages généraux
        filtered_chat = []
        for turn in st.session_state.state.chat:
            tags = getattr(turn, 'tags', [])
            # Garder si :
            # 1. C'est un message général (sans qid)
            # 2. C'est un message de la question courante
            # 3. C'est un message utilisateur
            if (not any(tag.startswith('qid:') for tag in tags) or
                any(f'qid:{qid}' in tag for tag in tags) or
                getattr(turn, 'role', '') == 'user'):
                filtered_chat.append(turn)
        st.session_state.state.chat = filtered_chat

    answers = dict(st.session_state.get("_v1_answers", {}) or {})
    answers[qid] = (answer_text or "").strip()
    st.session_state["_v1_answers"] = answers
    st.session_state[f"v1_active_ans_{qid}"] = answers[qid]

    ui = dict(st.session_state.state.user_inputs or {})
    ui["_v1_answers"] = dict(answers)
    ui[qid] = answers[qid]
    ui["_active_qid"] = qid
    ui["_eval_kind"] = "review_answer"
    st.session_state.state.user_inputs = ui

    st.session_state.state.chat.append(ChatTurn(role="user", content=answers[qid]))

    st.session_state.state.ui_action = action
    _invoke_and_store()

    new_chat = list(st.session_state.state.chat or [])
    
    # Prendre les 3 derniers messages assistant de la QUESTION COURANTE SEULEMENT
    feedback_key = f"_feedback_q_{qid}"
    filtered_messages = []
    for t in new_chat[-5:]:  # Regarder les 5 derniers
        tags = list(getattr(t, "tags", []) or [])
        # Ne garder que les messages qui ont le tag de la question courante
        if any(f"qid:{qid}" in tag for tag in tags):
            filtered_messages.append({
                "role": getattr(t, "role", "assistant"),
                "content": getattr(t, "content", ""),
                "tags": tags,
            })
    
    st.session_state[feedback_key] = filtered_messages[-2:]  # Garder max 2

    # DEBUG
    print(f"\n📦 STORED FEEDBACK for {qid}:")
    print(f"   feedback_key: {feedback_key}")
    print(f"   messages stored: {len(st.session_state[feedback_key])}")
    for i, msg in enumerate(st.session_state[feedback_key]):
        print(f"   msg {i}: tags={msg.get('tags', [])}, content length={len(msg.get('content', ''))}")

    ui2 = dict(st.session_state.state.user_inputs or {})
    verdict_map = dict(ui2.get("_qid_verdict", {}) or {})
    if qid not in verdict_map:
        must_revise = bool(ui2.get("_must_revise") is True)
        if not (answers.get(qid) or "").strip():
            verdict_map[qid] = "missing"
        else:
            verdict_map[qid] = "needs_improvement" if must_revise else "ok"
    ui2["_qid_verdict"] = verdict_map
    st.session_state.state.user_inputs = ui2
    st.session_state["_qid_verdict"] = verdict_map
def _clear_suggestions_in_state() -> None:
    if hasattr(st.session_state.state, "suggestions"):
        st.session_state.state.suggestions = []
    ui = dict(st.session_state.state.user_inputs or {})
    if "_suggestions" in ui:
        ui["_suggestions"] = []
    st.session_state.state.user_inputs = ui


def _infer_selected_field(step: str, m: Any | None) -> str:
    if step == "v1" and m is not None:
        return _get_active_qid(m)
    if step == "coach":
        return "mission_v1"
    if step == "v2":
        return "mission_v2"
    return "objective"


# ==========================================================
# Front orchestrator
# ==========================================================
def _get_mission(mid: str | None) -> Any | None:
    if not mid:
        return None
    return _mission_index().get(mid)


def _set_step(step: str) -> None:
    st.session_state._step = step
    # cleanup UI-only suggestion state when leaving coach
    if step != "coach":
        st.session_state["_coach_show_suggestions"] = False

def _start_mission(m: Any) -> None:
    st.session_state._mission_id = m.id
    st.session_state._v1_text = ""
    st.session_state._v2_text = ""
    st.session_state._compare = None

    st.session_state._v1_answers = {}
    st.session_state["_v1_delta_messages"] = []

    st.session_state["_qid_list"] = _qid_list_from_mission(m)
    st.session_state["_qid_index"] = 0
    st.session_state["_qid_verdict"] = {}
    
    st.session_state["_last_q_review_delta"] = []

    for key in list(st.session_state.keys()):
        if key.startswith("_feedback_q_"):
            del st.session_state[key]

    _clear_v1_widget_keys()
    _set_step("brief")

    prob = _get_problematic(m)
    qs = prob.get("questions") or []

    ui = dict(st.session_state.state.user_inputs or {})
    ui["mission_id"] = m.id
    ui["mission_title"] = m.title
    ui["mission_track"] = st.session_state.get("_track_id")
    ui["mission_family"] = st.session_state.get("_family_id")
    ui["objective"] = f"AI Mission: {m.title}"

    ui["_mission_ctx"] = {
        "id": m.id,
        "title": m.title,
        "story": getattr(m, "story", ""),
        "problematic": prob,
        "data": list(getattr(m, "data", []) or []),
        "constraints": list(getattr(m, "constraints", []) or []),
        "expected_tags": list(getattr(m, "expected_tags", []) or []),
        "level": getattr(m, "level", None),
        "domain": getattr(m, "domain", None),
    }

    qids = st.session_state.get("_qid_list") or []
    if qids:
        ui["_active_qid"] = qids[0]

    st.session_state.state.user_inputs = ui

    prompt = (prob.get("prompt") or getattr(m, "question", "") or "").strip()
    q_block = ""
    if qs:
        q_lines = []
        for i, q in enumerate(qs, start=1):
            q_lines.append(f"{i}. {q.get('q', '')}")
        q_block = "\n\n**Questions (V1 — one by one):**\n" + "\n".join(q_lines)

    _append_assistant(
        f"🎯 **Mission:** {m.title}\n\n"
        f"**Story:** {m.story}\n\n"
        f"**Problem / context:** {prompt}\n"
        f"{q_block}\n\n"
        f"When you're ready, go to **V1** and answer the questions (one by one).",
        tags=["coach", "mission", "brief"],
    )


def _save_v1_and_enter_coach(v1: str) -> None:
    st.session_state._v1_text = (v1 or "").strip()
    if not st.session_state._v1_text:
        return

    ui = dict(st.session_state.state.user_inputs or {})
    answers = dict(st.session_state.get("_v1_answers", {}) or {})

    ui["_v1_answers"] = answers
    ui.update({str(k): (v or "").strip() for k, v in answers.items()})

    if answers:
        non_empty = [k for k, v in answers.items() if (v or "").strip()]
        ui["_active_qid"] = str(non_empty[0] if non_empty else next(iter(answers.keys())))

    ui["mission_v1"] = st.session_state._v1_text
    ui["_last_submission"] = "v1"
    st.session_state.state.user_inputs = ui

    st.session_state.state.ui_action = "review_v1"
    _invoke_and_store()

    new_chat = list(st.session_state.state.chat or [])
    st.session_state["_v1_delta_messages"] = [
        {
            "role": getattr(t, "role", "assistant"),
            "content": getattr(t, "content", ""),
            "tags": list(getattr(t, "tags", []) or []),
        }
        for t in new_chat[-3:]  # last 3 messages
        if (getattr(t, "content", "") or "").strip() and getattr(t, "role", "") == "assistant"
    ]

    _set_step("coach")


def _save_v2(v2: str) -> None:
    st.session_state._v2_text = (v2 or "").strip()
    if not st.session_state._v2_text:
        return

    ui = dict(st.session_state.state.user_inputs or {})
    ui["mission_v2"] = st.session_state._v2_text
    st.session_state.state.user_inputs = ui

    _append_user_and_run(st.session_state._v2_text, channel="coach")


def _compare_v1_v2(m: Any, v1: str, v2: str) -> Dict[str, Any]:
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", (s or "").lower()).strip()

    v1n = norm(v1)
    v2n = norm(v2)

    tags = list(getattr(m, "expected_tags", []) or [])
    tag_hits_v1 = {t: (t in v1n) for t in tags}
    tag_hits_v2 = {t: (t in v2n) for t in tags}

    score_v1 = sum(1 for t in tags if tag_hits_v1.get(t))
    score_v2 = sum(1 for t in tags if tag_hits_v2.get(t))

    improved = [t for t in tags if (not tag_hits_v1.get(t)) and tag_hits_v2.get(t)]
    regressed = [t for t in tags if tag_hits_v1.get(t) and (not tag_hits_v2.get(t))]

    verdict = "V2 is better" if score_v2 >= score_v1 else "V1 is better (tags)"
    return {
        "mission_id": getattr(m, "id", None),
        "score_v1": score_v1,
        "score_v2": score_v2,
        "tags": tags,
        "hits_v1": tag_hits_v1,
        "hits_v2": tag_hits_v2,
        "improved": improved,
        "regressed": regressed,
        "verdict": verdict,
    }


# ==========================================================
# Sidebar reset
# ==========================================================
def _reset_all() -> None:
    st.session_state.state = CoachState()
    if getattr(st.session_state.state, "chat", None) is None:
        st.session_state.state.chat = []
    st.session_state.last = None

    st.session_state._mission_id = None
    st.session_state._step = "pick"
    st.session_state._v1_text = ""
    st.session_state._v2_text = ""
    st.session_state._compare = None

    st.session_state._v1_answers = {}
    st.session_state["_qid_list"] = []
    st.session_state["_qid_index"] = 0
    st.session_state["_qid_verdict"] = {}
    st.session_state["_last_q_review_delta"] = []

    st.session_state.pop("_track_id", None)
    st.session_state.pop("_family_id", None)

    st.session_state["_last_graph_changed"] = None
    st.session_state["_v1_delta_messages"] = []

    st.session_state["coach_draft"] = ""
    st.session_state["_clear_coach_draft"] = False
    st.session_state["_coach_show_draft"] = False
    st.session_state["_coach_show_suggestions"] = False
    st.session_state["_chat_active_channel"] = "coach"

    _clear_v1_widget_keys()
    st.rerun()


def _render_settings_panel(state: CoachState) -> None:
    """
    Settings panel (replaces sidebar).
    Contains: Reset, Mode, Download JSON, Debug toggle, Chat height.
    """
    with st.expander("⚙️ Settings", expanded=False):
        ui = dict(state.user_inputs or {})
        mode = (ui.get("_mode") or "auto").strip().lower()
        if mode not in ("auto", "builder", "critic"):
            mode = "auto"

        mode2 = st.radio(
            "Mode",
            ["auto", "builder", "critic"],
            index=["auto", "builder", "critic"].index(mode),
            horizontal=True,
            key="settings_mode",
        )
        ui["_mode"] = mode2
        state.user_inputs = ui

        st.session_state._chat_height = st.slider(
            "Chat height",
            min_value=380,
            max_value=900,
            value=int(st.session_state._chat_height),
            step=20,
            key="settings_chat_height",
        )

        st.session_state._ui_show_debug = st.toggle(
            "Show debug JSON",
            value=bool(st.session_state._ui_show_debug),
            key="settings_debug",
        )

        out = st.session_state.last or state_to_output_json(state)
        st.download_button(
            "⬇️ Download JSON",
            data=json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="alma_mission_output.json",
            mime="application/json",
            use_container_width=True,
            key="settings_download",
        )

        if st.button("🔄 Full reset", use_container_width=True, key="settings_reset"):
            _reset_all()


# ==========================================================
# Main panels
# ==========================================================
def _render_header(state: CoachState) -> None:
    st.title(_t("app_title"))
    return


def _render_mission_picker() -> None:
    st.subheader(_t("pick_title"))

    tracks = list_tracks(LIB)
    if not tracks:
        st.error(_t("no_tracks"))
        return

    if st.session_state.get("_track_id") is None:
        st.session_state["_track_id"] = tracks[0].id

    track_ids = [t.id for t in tracks]
    if st.session_state["_track_id"] not in track_ids:
        st.session_state["_track_id"] = track_ids[0]

    track_id = st.selectbox(
        _t("track"),
        track_ids,
        index=track_ids.index(st.session_state["_track_id"]),
        format_func=lambda x: next(t.title for t in tracks if t.id == x),
        key="picker_track",
    )
    st.session_state["_track_id"] = track_id

    families = list_families(LIB, track_id)
    if not families:
        st.warning(_t("no_families"))
        return

    fam_ids = [f.id for f in families]
    if st.session_state.get("_family_id") is None or st.session_state["_family_id"] not in fam_ids:
        st.session_state["_family_id"] = fam_ids[0]

    family_id = st.selectbox(
        _t("family"),
        fam_ids,
        index=fam_ids.index(st.session_state["_family_id"]),
        format_func=lambda x: next(f.title for f in families if f.id == x),
        key="picker_family",
    )
    st.session_state["_family_id"] = family_id

    missions = list_missions(LIB, track_id, family_id)
    if not missions:
        st.info(_t("no_missions"))
        return

    level = st.selectbox(_t("level"), ["all", "beginner", "intermediate", "advanced"], index=0, key="picker_level")
    domain = st.selectbox(_t("domain"), ["all"] + sorted({m.domain for m in missions}), index=0, key="picker_domain")

    # Small UX: quick search
    q = st.text_input("Search", value="", placeholder="Search in title/story…", key="picker_search").strip().lower()

    for m in missions:
        if level != "all" and getattr(m, "level", None) != level:
            continue
        if domain != "all" and getattr(m, "domain", None) != domain:
            continue
        if q:
            blob = f"{getattr(m,'title','')} {getattr(m,'story','')}".lower()
            if q not in blob:
                continue

        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(f"### {m.title}")
                st.caption(f"Level: {m.level} • Domain: {m.domain}")
                st.write(_safe_str(m.story, 220))
            with c2:
                if st.button(_t("start"), use_container_width=True, key=f"start_{m.id}"):
                    _start_mission(m)
                    st.rerun()


def _render_mission_brief(m: Any) -> None:
    st.subheader(_t("brief_title"))
    st.markdown(f"### {m.title}")
    st.caption(f"Level: {m.level} • Domain: {m.domain}")

    st.markdown(f"**{_t('story')}**")
    st.write(m.story)

    prob = _get_problematic(m)
    st.markdown(f"**{_t('problematic')}**")
    st.info(prob.get("prompt") or m.question)

    qs = prob.get("questions") or []
    if qs:
        st.markdown(f"**{_t('questions')}**")
        for i, q in enumerate(qs, start=1):
            st.write(f"{i}. {q.get('q','')}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{_t('data_available')}**")
        for x in (m.data or []):
            st.write(f"- {x}")
    with c2:
        st.markdown(f"**{_t('constraints')}**")
        for x in (m.constraints or []):
            st.write(f"- {x}")

    if st.button(_t("to_v1"), use_container_width=True, key="btn_to_v1"):
        _set_step("v1")
        st.rerun()
def _render_v1_editor(m: Any) -> None:
    st.subheader(_t("v1_title"))
    st.caption(_t("v1_caption"))

    prob = _get_problematic(m)
    prompt = (prob.get("prompt") or "").strip()
    qs = prob.get("questions") or []

    if prompt:
        st.markdown(f"**{_t('problematic')}**")
        st.info(prompt)

    # ------------------------------------------------------------
    # Fallback: free-text mission (no structured questions)
    # ------------------------------------------------------------
    if not qs:
        st.warning(_t("no_structured_q"))
        v1 = st.text_area(_t("v1_free_text"), value=st.session_state._v1_text, height=260)
        st.session_state._v1_text = v1
        c1, c2 = st.columns(2)
        with c1:
            if st.button(_t("send_v1"), use_container_width=True):
                _save_v1_and_enter_coach((v1 or "").strip())
                st.rerun()
        with c2:
            if st.button(_t("back_to_brief"), use_container_width=True):
                _set_step("brief")
                st.rerun()
        return

    # ------------------------------------------------------------
    # Structured questions: sequential V1
    # ------------------------------------------------------------
    qid_list = st.session_state.get("_qid_list") or _qid_list_from_mission(m)
    st.session_state["_qid_list"] = qid_list
    if not qid_list:
        st.error("Empty questions / missing IDs.")
        return

    qid = _get_active_qid(m)
    idx = int(st.session_state.get("_qid_index", 0) or 0)
    idx = max(0, min(idx, len(qid_list) - 1))

    st.progress((idx + 1) / max(1, len(qid_list)), text=f"Progress: {idx+1}/{len(qid_list)}")

    # Find question text
    qtext = ""
    for i, q in enumerate(qs, start=1):
        qid_i = str((q.get("id") or f"q{i}")).strip()
        if qid_i == qid:
            qtext = (q.get("q") or "").strip()
            break

    # Existing answers (drafts)
    answers = dict(st.session_state.get("_v1_answers", {}) or {})

    # Widget keys
    widget_key = f"v1_widget_ans_{qid}"
    state_key = f"v1_active_ans_{qid}"

    # Init widget value once
    if widget_key in st.session_state:
        initial = st.session_state.get(widget_key, "")
    else:
        initial = answers.get(qid, st.session_state.get(state_key, "")) or ""
        st.session_state[widget_key] = initial

    # Verdict (set after submit)
    verdict_map = dict(st.session_state.get("_qid_verdict", {}) or {})
    verdict = verdict_map.get(qid)

    badge_map = {
        "ok": ("✅", "OK"),
        "needs_improvement": ("🟠", "Needs improvement"),
        "missing": ("🔴", "Missing"),
        None: ("—", "—"),
    }
    icon, label = badge_map.get(verdict, ("—", str(verdict)))

    top = st.columns([3, 1])
    with top[0]:
        st.markdown(f"### {_t('question')} {idx+1}/{len(qid_list)} — `{qid}`")
        st.write(qtext)
    with top[1]:
        st.markdown(f"**{icon} {label}**")

    def _persist_current_draft() -> Dict[str, str]:
        txt = (st.session_state.get(widget_key, "") or "").strip()

        _answers = dict(st.session_state.get("_v1_answers", {}) or {})
        _answers[qid] = txt
        st.session_state["_v1_answers"] = _answers

        st.session_state[state_key] = txt

        ui = dict(st.session_state.state.user_inputs or {})
        ui["_v1_answers"] = dict(_answers)
        ui[qid] = txt
        ui["_active_qid"] = qid
        st.session_state.state.user_inputs = ui
        return _answers

    def _on_v1_change() -> None:
        _persist_current_draft()  # autosave when typing

    st.text_area(
        _t("your_answer"),
        key=widget_key,
        height=120,
        placeholder=_t("answer_placeholder"),
        on_change=_on_v1_change,
    )

    draft_answers = dict(st.session_state.get("_v1_answers", {}) or {})
    draft_answers[qid] = (st.session_state.get(widget_key, "") or "").strip()

    # Rule: can't go next unless submitted at least once AND non-empty answer
    has_submitted = (qid in verdict_map)
    current_ans = (draft_answers.get(qid) or "").strip()
    can_go_next = has_submitted and bool(current_ans)

    # Rule: compile only if all answers are filled (optionally: all submitted)
    all_filled = all((draft_answers.get(q) or "").strip() for q in qid_list)
    can_compile = all_filled

    nav = st.columns([1, 1, 1, 1])

    with nav[0]:
        if st.button(_t("prev"), use_container_width=True, disabled=(idx <= 0)):
            _persist_current_draft()
            _set_active_qid(qid_list[idx - 1], m)
            st.rerun()

    with nav[1]:
        if st.button(_t("submit"), use_container_width=True):
            _persist_current_draft()
            _submit_active_answer(m, st.session_state.get(widget_key, ""), action="evaluate")
            st.rerun()

    with nav[2]:
        next_disabled = (idx >= len(qid_list) - 1) or (not can_go_next)
        if st.button(_t("next"), use_container_width=True, disabled=next_disabled):
            _persist_current_draft()
            _set_active_qid(qid_list[idx + 1], m)
            st.rerun()

        if (idx < len(qid_list) - 1) and (not can_go_next):
            st.caption("➡️ To move to the next question: **answer** and click **Submit** at least once.")

    with nav[3]:
        if st.button(_t("compile_v1"), use_container_width=True, disabled=not can_compile):
            final_answers = _persist_current_draft()
            compiled = _compile_v1_from_answers(m, final_answers)
            st.session_state._v1_text = compiled
            _save_v1_and_enter_coach(compiled)
            st.rerun()

    with st.expander(_t("preview_v1")):
        st.code(_compile_v1_from_answers(m, draft_answers), language="markdown")

    # ------------------------------------------------------------
    # Afficher le feedback avec mise en valeur par type
    # ------------------------------------------------------------
    feedback_key = f"_feedback_q_{qid}"
    feedback = st.session_state.get(feedback_key, []) or []
    
    if feedback:
        st.divider()
        st.subheader(_t("coach_feedback_last"))
        
        for msg in feedback:
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            
            tags = msg.get("tags", [])
            role = msg.get('role', 'assistant')
            
            # Déterminer l'icône et le titre en fonction des tags
            if "builder" in tags:
                icon = "🧩"
                title = "**Coach Builder**"
                border_color = "#4CAF50"  # Vert
            elif "critic" in tags:
                icon = "🧠"
                title = "**Coach Critic**"
                border_color = "#FF9800"  # Orange
            elif "review_answer" in tags:
                icon = "📝"
                title = "**Révision**"
                border_color = "#2196F3"  # Bleu
            else:
                icon = "💬"
                title = "**Assistant**"
                border_color = "#9E9E9E"  # Gris
            
            # Extraire le qid des tags
            qid_tag = next((tag for tag in tags if tag.startswith("qid:")), "")
            if qid_tag:
                qid_display = qid_tag.replace("qid:", "")
            else:
                qid_display = ""
            
            # Afficher avec style
            with st.container(border=True):
                cols = st.columns([1, 11])
                with cols[0]:
                    st.markdown(f"<h1 style='text-align: center; margin: 0;'>{icon}</h1>", unsafe_allow_html=True)
                with cols[1]:
                    st.markdown(f"{title}")
                    if qid_display:
                        st.caption(f"Question: {qid_display}")
                    if tags and not qid_display:
                        st.caption(f"Tags: {', '.join(tags)}")
                    
                    # Afficher le contenu avec mise en forme
                    lines = content.split('\n')
                    formatted_content = []
                    for line in lines:
                        if line.strip().startswith('Hint'):
                            formatted_content.append(f"💡 {line}")
                        elif line.strip().startswith('Question'):
                            formatted_content.append(f"❓ {line}")
                        else:
                            formatted_content.append(line)
                    
                    st.markdown('\n'.join(formatted_content))

    if st.button(_t("back_to_brief"), use_container_width=True, key="btn_back_brief_from_v1"):
        _persist_current_draft()
        _set_step("brief")
        st.rerun()

def _render_coach_step(m: Any) -> None:
    st.subheader(_t("coach_title"))
    st.caption(_t("coach_caption"))

    delta = st.session_state.get("_v1_delta_messages", []) or []
    if delta:
        st.markdown(f"### {_t('review_v1_title')}")
        for msg in delta:
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            with st.container(border=True):
                st.caption(f"{msg.get('role','assistant')} • tags={msg.get('tags')}")
                st.markdown(content)
    else:
        st.info(_t("results_fallback"))

    st.divider()

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        if st.button(_t("builder"), use_container_width=True, key="btn_force_builder"):
            _run("force_builder")
            st.rerun()
    with c2:
        if st.button(_t("critic"), use_container_width=True, key="btn_force_critic"):
            _run("force_critic")
            st.rerun()
    with c3:
        if st.button(_t("to_v2"), use_container_width=True, key="btn_to_v2"):
            _set_step("v2")
            st.rerun()

def _render_v2_editor(m: Any) -> None:
    print(f"\n{'✏️'*40}")
    print(f"✏️ RENDER_V2_EDITOR - at {datetime.now().strftime('%H:%M:%S.%f')}")
    print(f"{'✏️'*40}")
    
    st.subheader(_t("v2_title"))
    st.caption(_t("v2_caption"))

    with st.expander(_t("v1_reminder"), expanded=False):
        v1 = (st.session_state.get("_v1_text") or "").strip()
        print(f"📄 V1 from session: length={len(v1)}")
        st.code(v1 or "_(empty)_", language="markdown")

    v2 = st.text_area(
        _t("your_v2"),
        value=st.session_state.get("_v2_text", ""),
        height=320,
        placeholder=_t("v2_placeholder"),
        key="v2_text_area",
    )
    st.session_state._v2_text = v2
    print(f"📝 V2 from text_area: length={len(v2)}")

    c1, c2, c3 = st.columns([1, 1, 1])

    # -------------------
    # Save V2
    # -------------------
    with c1:
        if st.button(_t("save_v2"), use_container_width=True, key="btn_save_v2"):
            print(f"\n💾 SAVE V2 BUTTON CLICKED")
            print(f"   v2 length: {len(v2)}")
            _save_v2(v2)
            st.success("Saved.")
            print(f"✅ V2 saved")

    # -------------------
    # Compare V1 vs V2 (BACKEND)
    # -------------------
    with c2:
        if st.button(_t("compare"), use_container_width=True, key="btn_compare"):
            print(f"\n{'🔍'*40}")
            print(f"🔍 COMPARE BUTTON CLICKED at {datetime.now().strftime('%H:%M:%S.%f')}")
            print(f"{'🔍'*40}")
            
            v1_txt = (st.session_state.get("_v1_text") or "").strip()
            v2_txt = (st.session_state.get("_v2_text") or "").strip()
            
            print(f"📄 V1 from session: length={len(v1_txt)}")
            print(f"   preview: {v1_txt[:100]}...")
            print(f"📝 V2 from session: length={len(v2_txt)}")
            print(f"   preview: {v2_txt[:100]}...")

            if not (v1_txt and v2_txt):
                print(f"❌ ERROR: Missing V1 or V2")
                print(f"   v1 empty: {not v1_txt}")
                print(f"   v2 empty: {not v2_txt}")
                st.warning("Need both V1 and V2.")
                return

            print(f"\n📤 Preparing to call graph...")
            
            # 1) Push V1/V2 into state (so backend node can read them)
            ui = dict(st.session_state.state.user_inputs or {})
            print(f"   Current ui keys: {list(ui.keys())}")
            print(f"   Current ui_action: {st.session_state.state.ui_action}")
            
            ui["mission_v1"] = v1_txt
            ui["mission_v2"] = v2_txt

            # (optional but robust) also set draft aliases used by other nodes
            ui["v1_draft"] = v1_txt
            ui["v2_draft"] = v2_txt

            # ✅ IMPORTANT: this is what your graph routing checks
            ui["_eval_kind"] = "progress_eval"
            ui["_progress_mode"] = "v1_vs_v2"
            
            print(f"\n⚙️ Setting user_inputs:")
            print(f"   _eval_kind = {ui['_eval_kind']}")
            print(f"   _progress_mode = {ui['_progress_mode']}")
            print(f"   mission_v1 length = {len(ui['mission_v1'])}")
            print(f"   mission_v2 length = {len(ui['mission_v2'])}")
            
            st.session_state.state.user_inputs = ui

            # ✅ IMPORTANT: UIAction must be allowed by your graph ("evaluate" exists)
            st.session_state.state.ui_action = "evaluate"
            print(f"\n🚀 Setting ui_action = 'evaluate'")
            print(f"   Calling _invoke_and_store()...")
            
            _invoke_and_store()
            
            print(f"✅ _invoke_and_store() completed")
            print(f"   New ui_action: {st.session_state.state.ui_action}")

            # 2) Read backend result:
            # Your progress_eval_node stores it in user_inputs["_progress_last"] (NOT state.progress_eval)
            ui2 = dict(st.session_state.state.user_inputs or {})
            pe = ui2.get("_progress_last")
            
            print(f"\n📥 Reading result from state:")
            print(f"   _progress_last found: {pe is not None}")
            if pe:
                print(f"   _progress_last type: {type(pe)}")
                if isinstance(pe, dict):
                    print(f"   keys: {list(pe.keys())}")
                    print(f"   verdict: {pe.get('verdict')}")
                    print(f"   strengths: {pe.get('strengths')}")
                    print(f"   gaps: {pe.get('gaps')}")
            else:
                print(f"   Available keys in user_inputs: {list(ui2.keys())}")
                # Chercher d'autres clés possibles
                for key in ['_progress_eval', '_progress_last_eval', 'progress_eval']:
                    if key in ui2:
                        print(f"   Found alternative key '{key}': {ui2[key] is not None}")

            # Backward-compat fallback (if you used old key names somewhere)
            if not pe:
                pe = ui2.get("_progress_eval") or ui2.get("_progress_last_eval")
                print(f"   Using fallback - found: {pe is not None}")

            # 3) Store + navigate
            st.session_state._compare = pe if isinstance(pe, dict) else None
            print(f"\n Stored in session_state._compare: {st.session_state._compare is not None}")
            if st.session_state._compare:
                print(f"   compare keys: {list(st.session_state._compare.keys())}")
            
            print(f"\n Navigating to compare step")
            _set_step("compare")
            print(f"{'🔍'*40}\n")
            st.rerun()

    # -------------------
    # Restart
    # -------------------
    with c3:
        if st.button(_t("restart"), use_container_width=True, key="btn_restart_from_v2"):
            print(f"\n RESTART BUTTON CLICKED")
            _reset_all()
def _render_compare(m: Any) -> None:
    st.subheader(_t("compare_title"))

    cmp = st.session_state.get("_compare", None)
    if not cmp:
        st.info(_t("no_compare"))
        return

    # Show verdict with styling
    verdict = cmp.get("verdict", "—")
    if verdict == "builder":
        st.error(f"### Verdict: {verdict}  (Needs improvement)")
    elif verdict == "approve":
        st.success(f"### Verdict: {verdict} ✅ (Approved)")
    else:
        st.info(f"### Verdict: {verdict}")

    # Show confidence
    if "confidence" in cmp:
        conf = float(cmp["confidence"])
        st.metric("Confidence", f"{conf:.2f}")

    st.divider()

    # Show strengths
    st.markdown("### ✅ Strengths")
    strengths = cmp.get("strengths", [])
    if strengths:
        for s in strengths:
            st.write(f"- {s}")
    else:
        st.write("—")

    # Show gaps / areas to improve
    st.markdown("### 🔧 Areas to improve")
    gaps = cmp.get("gaps", [])
    if gaps:
        for g in gaps:
            st.write(f"- {g}")
    else:
        st.write("—")

    st.divider()

    # Show next step
    next_step = cmp.get("next_step", {})
    if next_step:
        st.markdown("### 📌 Next step")
        st.write(f"**Action:** {next_step.get('action', '—')}")
        if next_step.get("why"):
            st.write(f"**Why:** {next_step.get('why')}")

    # Show reflective question
    question = cmp.get("reflective_question", "")
    if question:
        st.markdown("###  Reflective question")
        st.info(question)

    # Optional: raw debug
    with st.expander(" Raw data", expanded=False):
        st.json(cmp)

    st.divider()

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button(_t("restart"), use_container_width=True, key="btn_restart_from_compare"):
            _reset_all()
    with c2:
        if st.button("⬅️ Back to V2", use_container_width=True, key="btn_back_to_v2"):
            _set_step("v2")
            st.rerun()


# ==========================================================
# Chat UI (HTML renderer)
# ==========================================================
def _render_chat_filtered(
    state: CoachState,
    *,
    channel: str,
    allow_untagged: bool = False,
    height: int = 560,
) -> None:
    turns: List[ChatTurn] = list(state.chat or [])
    kept: List[ChatTurn] = []

    for t in turns:
        tags = list(getattr(t, "tags", []) or [])
        if channel in tags or (allow_untagged and not tags):
            kept.append(t)

    def _fmt_text(s: str) -> str:
        s = html.escape(s or "")
        s = s.replace("\n", "<br>")
        return s

    rows: List[str] = []
    for t in kept:
        role = "user" if getattr(t, "role", "") == "user" else "assistant"
        content = _safe_str(getattr(t, "content", ""), 6000)
        if not (content or "").strip():
            continue

        bubble_class = "alma-bubble-user" if role == "user" else "alma-bubble-assistant"
        row_class = "alma-row-user" if role == "user" else "alma-row-assistant"
        role_label = "You" if role == "user" else "ALMA"

        rows.append(
            f"""
<div class="alma-row {row_class}">
  <div class="alma-role">{html.escape(role_label)}</div>
  <div class="alma-bubble {bubble_class}">{_fmt_text(content)}</div>
</div>
            """.strip()
        )

    body = "\n".join(rows) if rows else '<div class="alma-empty">(no messages)</div>'

    html_doc = f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{
    margin: 0;
    padding: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, "Helvetica Neue", Arial;
  }}
  .alma-chatbox {{
    height: {int(height)}px;
    overflow-y: auto;
    border: 1px solid rgba(49, 51, 63, 0.15);
    border-radius: 14px;
    padding: 12px;
    background: rgba(255,255,255,0.02);
  }}
  .alma-row {{
    display: flex;
    gap: 10px;
    margin-bottom: 10px;
    align-items: flex-start;
  }}
  .alma-row-user {{ justify-content: flex-end; }}
  .alma-row-assistant {{ justify-content: flex-start; }}
  .alma-role {{
    font-size: 12px;
    opacity: 0.65;
    min-width: 42px;
    text-align: center;
    padding-top: 6px;
  }}
  .alma-bubble {{
    max-width: 82%;
    padding: 10px 12px;
    border-radius: 14px;
    line-height: 1.35;
    font-size: 14px;
    border: 1px solid rgba(49, 51, 63, 0.12);
    box-shadow: 0 1px 0 rgba(0,0,0,0.03);
    background: rgba(248,249,251,0.92);
  }}
  .alma-bubble-user {{ background: rgba(220, 235, 255, 0.75); }}
  .alma-bubble-assistant {{ background: rgba(248,249,251,0.92); }}
  .alma-empty {{ opacity: 0.6; padding: 8px; }}
</style>
</head>
<body>
  <div class="alma-chatbox" id="chatbox">
    {body}
  </div>
  <script>
    const el = document.getElementById("chatbox");
    el.scrollTop = el.scrollHeight;
  </script>
</body>
</html>
"""
    components.html(html_doc, height=int(height) + 40)


def _sug_to_dict(s: Any) -> Dict[str, Any]:
    if hasattr(s, "model_dump"):
        try:
            d = s.model_dump()
            return d if isinstance(d, dict) else {}
        except Exception:
            pass
    if hasattr(s, "dict"):
        try:
            d = s.dict()
            return d if isinstance(d, dict) else {}
        except Exception:
            pass
    if isinstance(s, dict):
        return s
    out: Dict[str, Any] = {}
    for k in ("value", "text", "why", "title", "id"):
        v = getattr(s, k, None)
        if v is not None:
            out[k] = v
    return out


def _sug_get(s: Any, key: str, default: Any = None) -> Any:
    d = _sug_to_dict(s)
    return d.get(key, default)


def _render_chat_tabs(state: CoachState, *, step: str, m: Any | None) -> None:
    # Apply deferred clear BEFORE widgets are created
    if st.session_state.get("_clear_coach_draft", False):
        st.session_state["coach_draft"] = ""
        st.session_state["_clear_coach_draft"] = False

    # Make sure flags exist
    st.session_state.setdefault("_chat_active_channel", "coach")
    st.session_state.setdefault("_coach_show_draft", False)
    st.session_state.setdefault("_coach_show_suggestions", False)

    def _apply_rag_rewrite_on_value(val: str) -> None:
        field = _infer_selected_field(step, m)
        st.session_state["_coach_show_draft"] = True

        _run("select", selected_field=field, selected_value=val)

        panel = getattr(st.session_state.state, "rag_panel", None) or {}
        rewrite = ""
        if isinstance(panel, dict):
            rewrite = (panel.get("rewrite") or "").strip()

        st.session_state["coach_draft"] = rewrite if rewrite else val

    # Single selector (view + send to)
    view = st.radio(
        "Send to",
        ["coach", "v1_help"],
        horizontal=True,
        index=0 if st.session_state.get("_chat_active_channel") == "coach" else 1,
        key="chat_channel_radio",
        help="Choose where your next message goes (and what is shown).",
    )
    st.session_state["_chat_active_channel"] = view

    chat_h = int(st.session_state.get("_chat_height", 620) or 620)
    coach_chat_h = max(360, min(760, chat_h - 120))
    help_chat_h = max(360, min(820, chat_h))

    # VIEW: V1 HELP
    if view == "v1_help":
        if step == "v1" and m is not None:
            prob = _get_problematic(m)
            qs = prob.get("questions") or []
            qid = _get_active_qid(m)

            qtext = ""
            for i, q in enumerate(qs, start=1):
                qid_i = str((q.get("id") or f"q{i}")).strip()
                if qid_i == qid:
                    qtext = (q.get("q") or "").strip()
                    break

            st.caption(_t("v1_help_header"))
            st.info(f"`{qid}` — {qtext}" if qtext else f"`{qid}`")
            st.caption(_t("v1_help_hint"))
        else:
            st.info("Help mode is mainly for step V1. You can still ask, but context is best in V1.")

        _render_chat_filtered(state, channel="v1_help", allow_untagged=False, height=help_chat_h)
        return

    # VIEW: COACH
    st.caption(_t("coach_chat_hint"))

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        if st.button(_t("suggestions"), use_container_width=True, key="coach_suggest_btn"):
            st.session_state["_coach_show_draft"] = True
            st.session_state["_coach_show_suggestions"] = True
            _run("suggest")
            st.rerun()

    with c2:
        if st.session_state.get("_coach_show_draft", False):
            if st.button("🧹 Clear draft", use_container_width=True, key="coach_clear_draft_btn"):
                st.session_state["_clear_coach_draft"] = True
                st.rerun()
        else:
            st.button("🧹 Clear draft", use_container_width=True, key="coach_clear_draft_btn_disabled", disabled=True)

    with c3:
        if st.session_state.get("_coach_show_draft", False):
            if st.button("🙈 Hide draft", use_container_width=True, key="coach_hide_draft_btn"):
                st.session_state["_coach_show_draft"] = False
                st.rerun()
        else:
            st.write("")

    # Suggestions grid (only after click)
    sugs = _get_suggestions_from_state(state)
    sugs = [_sug_to_dict(x) for x in sugs]

    if st.session_state.get("_coach_show_suggestions", False) and sugs:
        st.divider()

        head_c1, head_c2 = st.columns([3, 1])
        with head_c1:
            st.markdown("#### ✨ Suggestions (pick 1 → draft)")
        with head_c2:
            if st.button("✖️ Close", use_container_width=True, key="coach_hide_sugs_btn"):
                st.session_state["_coach_show_suggestions"] = False
                st.rerun()

        cols = st.columns(2, gap="large")
        col_i = 0
        opt_num = 0

        for s in sugs:
            val = (_sug_get(s, "value") or _sug_get(s, "text") or "").strip()
            why = (_sug_get(s, "why") or "").strip()
            if not val:
                continue

            opt_num += 1
            with cols[col_i]:
                with st.container(border=True):
                    st.markdown(f"**Option {opt_num}**")
                    st.write(val)
                    if why:
                        st.caption(why)

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("➡️ Draft", use_container_width=True, key=f"coach_pick_sug_{opt_num}"):
                            st.session_state["_coach_show_draft"] = True
                            st.session_state["coach_draft"] = val
                            st.rerun()

                    with b2:
                        if st.button("📚 RAG rewrite", use_container_width=True, key=f"coach_pick_sug_rag_{opt_num}"):
                            _apply_rag_rewrite_on_value(val)
                            st.rerun()

            col_i = 1 - col_i

    # Draft panel
    if st.session_state.get("_coach_show_draft", False):
        st.divider()
        st.markdown("#### 📝 Draft")

        st.text_area(
            "Your message (draft)",
            key="coach_draft",
            height=120,
            placeholder="Pick a suggestion or write here…",
        )

        send_cols = st.columns([1, 1, 2])
        with send_cols[0]:
            if st.button("📨 Send", use_container_width=True, key="coach_send_draft_btn"):
                txt = (st.session_state.get("coach_draft") or "").strip()
                if txt:
                    cmd = txt.strip().lower()
                    if cmd == "/builder":
                        _run("force_builder")
                    elif cmd == "/critic":
                        _run("force_critic")
                    else:
                        _append_user_and_run(txt, action="chat", channel="coach")

                    st.session_state["_coach_show_suggestions"] = False
                    _clear_suggestions_in_state()

                    st.session_state["_clear_coach_draft"] = True
                    st.rerun()

        with send_cols[1]:
            if st.button("➕ Keep", use_container_width=True, key="coach_keep_draft_btn"):
                st.toast("Draft kept.")

        panel = getattr(state, "rag_panel", None)
        if isinstance(panel, dict) and panel:
            with st.expander("🔎 Debug RAG panel", expanded=False):
                st.json(panel)

    # Coach chat history
    st.divider()
    st.markdown("#### 💬 Coach chat")
    _render_chat_filtered(state, channel="coach", allow_untagged=False, height=coach_chat_h)


# ==========================================================
# Main
# ==========================================================
def main() -> None:
    st.set_page_config(page_title=_t("app_title"), layout="wide", initial_sidebar_state="collapsed")

    _init_state()
    _inject_css()

    state: CoachState = st.session_state.state

    m = _get_mission(st.session_state._mission_id)
    step = st.session_state._step

    st.divider()
    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        if step == "pick":
            _render_mission_picker()
        elif step == "brief":
            if not m:
                st.session_state._step = "pick"
                st.rerun()
            _render_mission_brief(m)
        elif step == "v1":
            if not m:
                st.session_state._step = "pick"
                st.rerun()
            _render_v1_editor(m)
        elif step == "coach":
            if not m:
                st.session_state._step = "pick"
                st.rerun()
            _render_coach_step(m)
        elif step == "v2":
            if not m:
                st.session_state._step = "pick"
                st.rerun()
            _render_v2_editor(m)
        elif step == "compare":
            if not m:
                st.session_state._step = "pick"
                st.rerun()
            _render_compare(m)
        else:
            st.session_state._step = "pick"
            st.rerun()

    with right:
        st.subheader(_t("chat_title"))
        st.caption(_t("chat_hint"))
        _render_settings_panel(state)

        ch = st.session_state.get("_chat_active_channel", "coach")
        st.caption(f"Next message will go to: **{ch}**")

        _render_chat_tabs(state, step=step, m=m)

        msg = st.chat_input(_t("chat_input"), key="chat_input_single")
        if msg:
            cmd = msg.strip().lower()
            if cmd == "/builder":
                _run("force_builder")
            elif cmd == "/critic":
                _run("force_critic")
            else:
                channel = st.session_state.get("_chat_active_channel", "coach")
                _append_user_and_run(msg, action="chat", channel=channel)
            st.rerun()

        if st.session_state._ui_show_debug:
            st.divider()
            st.subheader("Debug JSON")
            out = st.session_state.last or state_to_output_json(state)
            st.code(json.dumps(out, ensure_ascii=False, indent=2), language="json")


if __name__ == "__main__":
    main()
