# app/agents/rewrite_with_rag.py
from __future__ import annotations

from typing import Any, Dict

from app.llm.client import LLMClient
from app.llm.json import llm_json

REWRITE_SYSTEM = """You are ALMA Copilot.
You must explain ONE selected suggestion using the provided RAG chunk,
and produce a short contextual reformulation tailored to the user's objective.

Return ONLY valid JSON with EXACT keys:
{
  "definition": "...",
  "minimal_test": "...",
  "common_pitfall": "...",
  "reformulation_for_this_project": "..."
}

Rules:
- definition <= 50 words
- minimal_test <= 25 words
- common_pitfall <= 20 words
- reformulation_for_this_project <= 40 words
- Must be specific to the objective (use the unit/context if possible).
- No extra keys.
"""


def rewrite(
    client: LLMClient,
    *,
    objective: str,
    field: str,
    suggestion_value: Any,
    rag_chunk: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "objective": objective,
        "field": field,
        "suggestion_value": suggestion_value,
        "context": context,
        "rag_chunk": {
            "chunk_id": rag_chunk.get("chunk_id"),
            "title": rag_chunk.get("title"),
            "text": rag_chunk.get("text"),
            "minimal_test": rag_chunk.get("minimal_test"),
            "common_pitfall": rag_chunk.get("common_pitfall"),
            "recommended_question": rag_chunk.get("recommended_question"),
        },
    }
    return llm_json(
        client,
        system=REWRITE_SYSTEM,
        prompt=f"INPUT:\n{payload}",
        temperature=0.2,
    )
