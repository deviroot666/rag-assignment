"""baseline 검색기: baseline/rag_baseline/chroma_db(코사인, e5-small)에서 Top-K 검색.
또 청크 전체를 eval/chunks_baseline.json으로 내보낸다 (--export).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
CONTEST = Path(__file__).resolve().parent.parent
DB_DIR = CONTEST / "baseline" / "rag_baseline" / "chroma_db"
CHUNKS = CONTEST / "eval" / "chunks_baseline.json"
EMBED_MODEL = "intfloat/multilingual-e5-small"
SEED = 42

_state = {}


def _load():
    if not _state:
        import random
        import numpy as np
        import torch
        import chromadb
        from sentence_transformers import SentenceTransformer
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        _state["col"] = chromadb.PersistentClient(str(DB_DIR)).get_collection("contest")
        _state["model"] = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _state["col"], _state["model"]


def search_many(questions, k=5):
    """질문 리스트 -> 질문별 [{'text','page'}]  (Top-k, 유사도 순)"""
    col, model = _load()
    emb = model.encode(["query: " + q for q in questions], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=emb, n_results=k)
    return [[{"text": d[:500], "page": m["page"]} for d, m in zip(docs, metas)]
            for docs, metas in zip(res["documents"], res["metadatas"])]


def export_chunks():
    col, _ = _load()
    r = col.get(include=["documents", "metadatas"])
    rows = sorted(({"id": i, "page": m["page"], "text": d}
                   for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])), key=lambda x: x["id"])
    CHUNKS.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"청크 {len(rows)}개 -> {CHUNKS}")


if __name__ == "__main__":
    if "--export" in sys.argv:
        export_chunks()
