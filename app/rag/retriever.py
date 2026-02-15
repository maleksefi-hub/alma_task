# app/rag/retriever.py
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from app.rag.build_index import build_defs_index, META_PATH, INDEX_PATH

# ----------------------------
# In-memory caches (per process)
# ----------------------------
_MODEL_CACHE: Dict[str, SentenceTransformer] = {}

_META_CACHE: Optional[Dict[str, Any]] = None
_META_MTIME: Optional[float] = None

_CHUNKS_CACHE: Optional[List[Dict[str, Any]]] = None
_CHUNKS_PATH_CACHE: Optional[str] = None
_CHUNKS_MTIME: Optional[float] = None

_FAISS_INDEX_CACHE: Any = None
_FAISS_INDEX_PATH_CACHE: Optional[str] = None
_FAISS_MTIME: Optional[float] = None


def _get_model(model_name: str) -> SentenceTransformer:
    m = _MODEL_CACHE.get(model_name)
    if m is None:
        m = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name] = m
    return m


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_chunks_from_jsonl(path: str) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            chunks.append(json.loads(s))
    return chunks


def _resolve_path(base_file: str, maybe_path: str) -> str:
    """
    Resolve path robustly:
    1) absolute -> return
    2) try as-is relative to CWD
    3) else relative to the directory containing base_file (meta.json)
    """
    p = os.path.expanduser(str(maybe_path or "").strip())
    if not p:
        return p

    if os.path.isabs(p):
        return p

    p1 = os.path.normpath(p)
    if os.path.exists(p1):
        return p1

    base_dir = os.path.dirname(os.path.abspath(base_file))
    p2 = os.path.normpath(os.path.join(base_dir, p))
    return p2


def _load_meta() -> Dict[str, Any]:
    """
    Loads meta.json with a simple mtime-based cache.
    If missing/broken, rebuild.
    """
    global _META_CACHE, _META_MTIME

    if not os.path.exists(META_PATH):
        _META_CACHE = build_defs_index()
        _META_MTIME = None
        return _META_CACHE

    try:
        mtime = os.path.getmtime(META_PATH)
    except Exception:
        mtime = None

    if _META_CACHE is not None and _META_MTIME is not None and mtime == _META_MTIME:
        return _META_CACHE

    meta = _load_json(META_PATH)
    if not isinstance(meta, dict) or not meta:
        meta = build_defs_index()
        _META_CACHE = meta
        _META_MTIME = None
        return meta

    _META_CACHE = meta
    _META_MTIME = mtime
    return meta


def _get_chunks_and_ids(meta: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Support both formats:
    - inline: meta["chunks"] is a list of dict
    - jsonl: meta["chunks_path"] points to .jsonl
    Caches chunks in memory (mtime-based) when using jsonl.
    """
    global _CHUNKS_CACHE, _CHUNKS_PATH_CACHE, _CHUNKS_MTIME

    # ids
    ids: List[str] = []
    if isinstance(meta.get("chunk_ids"), list):
        ids = [str(x) for x in (meta.get("chunk_ids") or [])]

    # inline chunks
    if isinstance(meta.get("chunks"), list):
        chunks = meta["chunks"]  # type: ignore[assignment]
        if not ids:
            ids = [str(c.get("chunk_id", "")) for c in chunks]
        return chunks, ids

    # jsonl chunks
    cp = meta.get("chunks_path")
    if not cp:
        raise KeyError(
            f"Meta missing 'chunks' and 'chunks_path'. META_PATH={META_PATH} keys={sorted(meta.keys())}"
        )

    cp_resolved = _resolve_path(META_PATH, str(cp))
    if not os.path.exists(cp_resolved):
        raise FileNotFoundError(f"chunks_path not found: {cp_resolved} (from {cp})")

    # cache by (path, mtime)
    try:
        mtime = os.path.getmtime(cp_resolved)
    except Exception:
        mtime = None

    if (
        _CHUNKS_CACHE is not None
        and _CHUNKS_PATH_CACHE == cp_resolved
        and _CHUNKS_MTIME is not None
        and mtime == _CHUNKS_MTIME
    ):
        chunks = _CHUNKS_CACHE
    else:
        chunks = _load_chunks_from_jsonl(cp_resolved)
        _CHUNKS_CACHE = chunks
        _CHUNKS_PATH_CACHE = cp_resolved
        _CHUNKS_MTIME = mtime

    if not ids:
        ids = [str(c.get("chunk_id", "")) for c in chunks]

    return chunks, ids


def _get_faiss_index(idx_path_resolved: str) -> Any:
    """
    Loads FAISS index with mtime-based cache.
    """
    global _FAISS_INDEX_CACHE, _FAISS_INDEX_PATH_CACHE, _FAISS_MTIME

    try:
        mtime = os.path.getmtime(idx_path_resolved)
    except Exception:
        mtime = None

    if (
        _FAISS_INDEX_CACHE is not None
        and _FAISS_INDEX_PATH_CACHE == idx_path_resolved
        and _FAISS_MTIME is not None
        and mtime == _FAISS_MTIME
    ):
        return _FAISS_INDEX_CACHE

    import faiss  # type: ignore

    index = faiss.read_index(idx_path_resolved)
    _FAISS_INDEX_CACHE = index
    _FAISS_INDEX_PATH_CACHE = idx_path_resolved
    _FAISS_MTIME = mtime
    return index


def retrieve(*, query: str, topk: int = 1, k: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Returns top-k chunk dicts.
    Uses FAISS if present, else cosine fallback.

    Compatible call styles:
    - retrieve(query="...", topk=3)
    - retrieve(query="...", k=3)
    """
    if k is not None:
        topk = int(k)
    topk = max(1, int(topk))

    meta = _load_meta()

    model_name = meta.get("model_name") or "sentence-transformers/all-MiniLM-L6-v2"
    model = _get_model(model_name)

    q = model.encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")  # (1, dim)

    chunks, _ids = _get_chunks_and_ids(meta)

    # Prefer index_path from meta if provided, else default INDEX_PATH
    idx_path = meta.get("index_path")
    if isinstance(idx_path, str) and idx_path.strip():
        idx_path_resolved = _resolve_path(META_PATH, idx_path.strip())
    else:
        idx_path_resolved = INDEX_PATH

    # --- FAISS ---
    if meta.get("index_kind") == "faiss_ip" and os.path.exists(idx_path_resolved):
        try:
            index = _get_faiss_index(idx_path_resolved)
            _scores, idx = index.search(q, topk)
            out: List[Dict[str, Any]] = []
            for j in idx[0]:
                jj = int(j)
                if jj < 0:
                    continue
                if 0 <= jj < len(chunks):
                    out.append(chunks[jj])
            return out
        except Exception:
            # fall through
            pass

    # --- cosine fallback ---
    emb_list = meta.get("embeddings")
    if emb_list is None:
        return []

    emb = np.asarray(emb_list, dtype="float32")  # (n, dim)
    if emb.ndim != 2 or emb.shape[0] != len(chunks):
        return []

    sims = emb @ q[0]  # (n,)
    order = np.argsort(-sims)[:topk]
    return [chunks[int(i)] for i in order]
