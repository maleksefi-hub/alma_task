# app/llm/client.py
from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable, Any, Dict, List


# -------------------------
# Interface attendue par les agents
# -------------------------
@runtime_checkable
class LLMClient(Protocol):
    def generate(self, *, system: str, prompt: str, temperature: float = 0.2) -> str: ...


# -------------------------
# Offline fallback client (no crash if HF_TOKEN missing)
# -------------------------
class NoTokenClient:
    """
    Fallback offline: keeps the demo usable even without HF_TOKEN.
    Returns ONE controlled question (<=2 sentences), no solution.
    """

    def generate(self, *, system: str, prompt: str, temperature: float = 0.2) -> str:
        return _fallback_controlled_question(prompt or "")

    # Optional compatibility for llm_text(): it may try llm.chat(messages=..., temperature=...)
    def chat(self, *, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        last_user = ""
        for m in reversed(messages or []):
            if str(m.get("role") or "").strip().lower() == "user":
                last_user = str(m.get("content") or "")
                break
        return _fallback_controlled_question(last_user)


def _fallback_controlled_question(text: str) -> str:
    """
    Controlled builder policy (D1):
    - 1 question max
    - <= 2 sentences
    - no step-by-step solution
    - rewrite solutiony requests into a "minimal test" question
    """
    s = (text or "").strip()

    # If user asks for steps/solution, convert to minimal-test question
    solutiony = bool(
        re.search(
            r"\b(step\s*\d+|étape\s*\d+|voici\s+la\s+solution|solution|fais|fait|dois|implémente|écris\s+le\s+code|code\s+complet)\b",
            s,
            flags=re.IGNORECASE,
        )
    )

    # Pull some keywords for context
    # Keep it extremely simple to avoid hallucinating domain content
    kw = []
    for token in re.findall(r"[A-Za-zÀ-ÿ0-9_\-]{3,}", s)[:8]:
        t = token.lower()
        if t in {"avec", "pour", "dans", "sans", "mais", "donc", "alors", "comme", "plus", "moins"}:
            continue
        kw.append(token)
    context = (" (" + ", ".join(kw[:5]) + ")") if kw else ""

    if solutiony:
        return (
            f"Quel test minimal vérifierait que ça marche correctement{context} ? "
            "Quel résultat attendu te prouverait que c’est bon ?"
        )

    # Default controlled reflective question
    return (
        f"Quelle hypothèse précise veux-tu valider en premier{context} ? "
        "Quelle mesure te dira clairement si tu avances ?"
    )


# -------------------------
# HF Router client (OpenAI-compatible)
# -------------------------
class HFRouterClient:
    """
    HF Router (OpenAI-compatible).
    Requis:
      - pip install openai
      - export HF_TOKEN=...
    Optionnels:
      - export HF_BASE_URL=https://router.huggingface.co/v1
      - export HF_MODEL=meta-llama/Llama-3.1-8B-Instruct
      - export HF_MAX_TOKENS=900
    """

    def __init__(self) -> None:
        token = (os.getenv("HF_TOKEN") or "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN is missing. Export HF_TOKEN=...")

        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("Missing dependency: openai. Install: pip install openai") from e

        self.client = OpenAI(
            api_key=token,
            base_url=(os.getenv("HF_BASE_URL") or "https://router.huggingface.co/v1").strip(),
        )
        self.model = (os.getenv("HF_MODEL") or "meta-llama/Llama-3.1-8B-Instruct").strip()
        self.max_tokens = int(os.getenv("HF_MAX_TOKENS") or "900")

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
        return (resp.choices[0].message.content or "").strip()


# -------------------------
# Factory : HF-only (no other provider)
# -------------------------
def get_llm_client() -> LLMClient:
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not token:
        print(" HF_TOKEN manquant - utilisation du FALLBACK CLIENT (NoTokenClient)")
        return NoTokenClient()
    print("HF_TOKEN trouvé - utilisation du HF Router")
    return HFRouterClient()