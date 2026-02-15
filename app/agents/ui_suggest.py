# app/agents/ui_suggest.py
from __future__ import annotations

from app.state import CoachState
from app.llm.hf_router import HFRouterClient
from app.agents.suggester import suggest_top3  

def run(state: CoachState) -> CoachState:
    obj = (state.user_inputs.get("objective") or "").strip()
    if not obj:
        state.suggestions = None
        state.ui_action = "idle"
        
        state.stop_reason = "NO_OBJECTIVE"
        return state

    llm = HFRouterClient()
    ctx = {k: v for k, v in state.user_inputs.items() if not k.startswith("_") and k != "objective"}
    state.suggestions = suggest_top3(llm, objective=obj, context=ctx)

    state.ui_action = "select"
    return state
