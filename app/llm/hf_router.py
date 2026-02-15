# app/llm/hf_router.py
from __future__ import annotations
import os

from app.llm.base import LLMClient

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class HFRouterClient(LLMClient):
    def __init__(self) -> None:
        if OpenAI is None:
            raise RuntimeError("openai package missing. Install: pip install openai")

        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Missing HF_TOKEN in environment.")

        self.client = OpenAI(
            api_key=token,
            base_url=os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1"),
        )
        self.model = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct:novita").strip()
        self.max_tokens = int(os.getenv("HF_MAX_TOKENS", "900"))

    def generate(self, *, system: str, prompt: str, temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""
