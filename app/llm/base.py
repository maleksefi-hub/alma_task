# app/llm/base.py
from __future__ import annotations
from typing import Protocol

class LLMClient(Protocol):
    def generate(self, *, system: str, prompt: str, temperature: float = 0.2) -> str: ...
