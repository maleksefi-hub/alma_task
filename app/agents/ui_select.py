# app/agents/ui_select.py
from __future__ import annotations

from app.state import CoachState
from app.llm.hf_router import HFRouterClient
from app.rag.retriever import retrieve  
from app.agents.rewrite_with_rag import rewrite  


def run(state: CoachState) -> CoachState:
    obj = (state.user_inputs.get("objective") or "").strip()
    field = state.selected_field
    val = state.selected_value

    if not obj or not field or val is None:
        state.ui_action = "idle"
        return state

    # applique le choix dans user_inputs
    state.user_inputs[field] = val

    # RAG + rewrite
    query = f"objective: {obj}\nfield: {field}\nvalue: {val}"
    chunks = retrieve(query=query, topk=6)

    llm = HFRouterClient()

    ctx = {
        k: v
        for k, v in (state.user_inputs or {}).items()
        if not str(k).startswith("_") and k != "objective"
    }
    hit = chunks[0] if chunks else {}

    rw = rewrite(
        llm,
        objective=obj,
        field=field,
        suggestion_value=val,
        rag_chunk=hit,
        context=ctx,
    )

    state.rag_panel = {"field": field, "value": val, "chunks": chunks, "rewrite": rw}

    state.ui_action = "idle"
    return state
