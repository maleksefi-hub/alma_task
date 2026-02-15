# app/llm/json.py
from __future__ import annotations

import json
from typing import Any, Dict, Optional


def _extract_first_json_object(text: str) -> Optional[str]:
    """
    Extract the first top-level JSON object {...} from a messy LLM output
    using brace matching (no regex recursion).
    Returns None if not found.
    """
    if not text:
        return None

    s = text.strip()

    # Find first '{'
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        # not in string
        if ch == '"':
            in_string = True
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    return None


def _strip_trailing_commas(js: str) -> str:
    """
    Remove trailing commas before } or ] (common LLM mistake).
    This is safe enough for LLM outputs.
    """
    out = []
    i = 0
    in_string = False
    escape = False

    while i < len(js):
        ch = js[i]

        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        # remove ",}" or ",]" ignoring whitespace between
        if ch == ",":
            j = i + 1
            while j < len(js) and js[j] in " \t\r\n":
                j += 1
            if j < len(js) and js[j] in "}]":
                # skip this comma
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)
def _parse_llm_json_output(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return {"data": raw}

    txt = str(raw or "").strip()

    candidate = _extract_first_json_object(txt) or txt
    try:
        return json.loads(candidate)
    except Exception:
        candidate2 = _strip_trailing_commas(candidate)
        return json.loads(candidate2)

def llm_json(llm: Any, system: str, user: str, *, temperature: float = 0.2) -> Dict[str, Any]:
    """
    Calls llm.generate(...) and returns parsed JSON.
    Compatible with different LLM client signatures:
      - generate(prompt=...)
      - generate(system=..., prompt=...)
      - generate(messages=[...])
      - generate(text=...)
    Robust to extra text around JSON and trailing commas.
    """
    import inspect

    gen = getattr(llm, "generate", None)
    if gen is None:
        raise TypeError(f"{type(llm).__name__} has no .generate() method")

    sig = inspect.signature(gen)
    params = set(sig.parameters.keys())

    # Build candidate payloads depending on expected signature
    prompt = f"SYSTEM:\n{system}\n\nUSER:\n{user}\n\nReturn ONLY valid JSON."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    kwargs: Dict[str, Any] = {}

    # Temperature naming differences
    if "temperature" in params:
        kwargs["temperature"] = temperature
    elif "temp" in params:
        kwargs["temp"] = temperature

    # Preferred: messages API
    if "messages" in params:
        kwargs["messages"] = messages

    # Common prompt parameter names
    elif "prompt" in params:
        kwargs["prompt"] = prompt
        if "system" in params:
            kwargs["system"] = system  # some clients accept both
    elif "text" in params:
        kwargs["text"] = prompt
    elif "input" in params:
        kwargs["input"] = prompt

    # Some clients use "user_prompt"/"system_prompt"
    else:
        if "system_prompt" in params:
            kwargs["system_prompt"] = system
        if "user_prompt" in params:
            kwargs["user_prompt"] = user
        # fallback: if it accepts a single positional argument
        if not kwargs:
            # try calling with a single string
            raw = gen(prompt)
            return _parse_llm_json_output(raw)

    raw = gen(**kwargs)
    return _parse_llm_json_output(raw)
