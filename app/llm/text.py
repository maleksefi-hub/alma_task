# app/llm/text.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
import inspect
import os


def _extract_text(out: Any) -> str:
    if out is None:
        return ""
    if isinstance(out, str):
        return out
    if isinstance(out, dict):
        # common keys
        for k in ("response", "content", "text", "output", "generated_text"):
            if isinstance(out.get(k), str):
                return out[k]

        # OpenAI-like: {"message": {"content": "..."}}
        msg = out.get("message")
        if isinstance(msg, dict):
            if isinstance(msg.get("content"), str):
                return msg["content"]
            if isinstance(msg.get("text"), str):
                return msg["text"]

        # OpenAI-like: {"choices":[{"message":{"content":"..."}}]}
        choices = out.get("choices")
        if isinstance(choices, list) and choices:
            ch0 = choices[0] or {}
            msg0 = ch0.get("message") or {}
            if isinstance(msg0, dict) and isinstance(msg0.get("content"), str):
                return msg0["content"]

    return str(out)


def _call_fn_strict(fn: Any, *, kwargs: Dict[str, Any], args: Optional[List[Any]] = None) -> Any:
    """
    Call fn with:
      - if accepts **kwargs => send all kwargs
      - else => filter kwargs by signature params
    Optionally also passes positional args (for clients that expect generate(messages)).
    """
    args = args or []
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(*args, **kwargs)

    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _split_system_and_prompt(messages: List[Dict[str, str]]) -> tuple[str, str]:
    system_parts: List[str] = []
    prompt_parts: List[str] = []

    for m in messages or []:
        role = str(m.get("role") or "user").strip().lower()
        content = str(m.get("content") or "").strip()
        if not content:
            continue

        if role == "system":
            system_parts.append(content)
        else:
            prompt_parts.append(f"{role.upper()}: {content}")

    system = "\n\n".join(system_parts).strip()
    prompt = "\n\n".join(prompt_parts).strip()
    return system, prompt


def llm_text(llm: Any, messages: List[Dict[str, str]], *, temperature: float | None = None) -> str:
    """
    Robust text generation compatible with:
      - generate(system=..., prompt=..., temperature=...)
      - generate(messages=..., temperature=...)
      - generate(messages)  (positional)
      - chat(messages=..., temperature=...)
      - callable(messages) or callable(prompt)
    """
    if temperature is None:
        temperature = float(os.getenv("ALMA_TEMPERATURE", "0.2"))

    system, prompt = _split_system_and_prompt(messages)

    # If prompt empty but system exists, provide a minimal prompt
    if not prompt and system:
        prompt = "OK"
    if not prompt:
        raise ValueError("llm_text: empty prompt (messages empty).")

    # 1) generate(...)
    if hasattr(llm, "generate"):
        fn = getattr(llm, "generate")

        # try generate(system=..., prompt=...)
        try:
            out = _call_fn_strict(
                fn,
                kwargs={"system": system, "prompt": prompt, "temperature": temperature},
            )
            txt = _extract_text(out).strip()
            if txt:
                return txt
        except TypeError:
            pass

        # try generate(messages=...)
        try:
            out = _call_fn_strict(
                fn,
                kwargs={"messages": messages, "temperature": temperature},
            )
            txt = _extract_text(out).strip()
            if txt:
                return txt
        except TypeError:
            pass

        # try generate(messages) positional
        try:
            out = _call_fn_strict(fn, kwargs={}, args=[messages])
            txt = _extract_text(out).strip()
            if txt:
                return txt
        except TypeError:
            pass

    # 2) chat(messages=...)
    if hasattr(llm, "chat"):
        fn = getattr(llm, "chat")
        try:
            out = _call_fn_strict(
                fn,
                kwargs={"messages": messages, "temperature": temperature},
            )
            txt = _extract_text(out).strip()
            if txt:
                return txt
        except TypeError:
            pass

    # 3) callable(messages) then callable(prompt)
    if callable(llm):
        try:
            out = llm(messages)  # some clients accept messages directly
            txt = _extract_text(out).strip()
            if txt:
                return txt
        except Exception:
            pass

        out = llm(prompt)
        txt = _extract_text(out).strip()
        if txt:
            return txt

    raise TypeError("llm_text: incompatible LLM client (no generate/chat/callable).")
