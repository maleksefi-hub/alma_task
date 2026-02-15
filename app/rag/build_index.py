from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.rag.chunks import CHUNKS

# Align with app/rag/retriever.py
DATA_DIR = os.getenv("ALMA_RAG_DIR", "data")
INDEX_PATH = os.getenv("ALMA_FAISS_INDEX", os.path.join(DATA_DIR, "index.faiss"))
CHUNKS_PATH = os.getenv("ALMA_CHUNKS_PATH", os.path.join(DATA_DIR, "chunks.jsonl"))
META_PATH = os.getenv("ALMA_RAG_META_PATH", os.path.join(DATA_DIR, "meta.json"))
EMB_MODEL = os.getenv("ALMA_EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def _ensure_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _make_text(c: Dict[str, Any]) -> str:
    parts = [
        f"TITLE: {c.get('title','')}",
        f"TAGS: {', '.join(c.get('tags', []))}",
        f"TEXT: {c.get('text','')}",
        f"MIN_TEST: {c.get('minimal_test','')}",
        f"PITFALL: {c.get('common_pitfall','')}",
        f"Q: {c.get('recommended_question','')}",
    ]
    return "\n".join([p for p in parts if p.strip()])


def build_defs_index(model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Build embeddings + FAISS index (cosine via IP on normalized vectors),
    and write files that app/rag/retriever.py actually uses:
      - data/chunks.jsonl
      - data/index.faiss
      - data/meta.json (optional)
    """
    _ensure_dir()
    model_name = (model_name or EMB_MODEL).strip()

    # 1) Write chunks.jsonl (retriever loads this)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in CHUNKS:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 2) Embed
    model = SentenceTransformer(model_name)
    texts: List[str] = []
    ids: List[str] = []
    for c in CHUNKS:
        ids.append(str(c["chunk_id"]))
        texts.append(_make_text(c))

    emb = model.encode(texts, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    # 3) Build FAISS
    index_kind = "cosine_fallback"
    try:
        import faiss  # type: ignore

        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)  # cosine because normalized
        index.add(emb)
        faiss.write_index(index, INDEX_PATH)
        index_kind = "faiss_ip"
    except Exception:
        # If FAISS not available, keep embeddings in meta for debugging
        pass

    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "index_kind": index_kind,
        "model_name": model_name,
        "count": len(ids),
        "chunk_ids": ids,
        "chunks_path": CHUNKS_PATH,
        "index_path": INDEX_PATH,
        "embeddings": emb.tolist() if index_kind != "faiss_ip" else None,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


if __name__ == "__main__":
    meta = build_defs_index()
