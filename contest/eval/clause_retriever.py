"""run05: 조항 단위 청크(eval/chunks_clause.json) + e5-small 임베딩(numpy 코사인) 후보 30개 -> bge-reranker-v2-m3 재순위.
run02에서 청킹만 바꾼 것이다. 임베딩은 eval/clause_emb.npy에 캐시한다(청크가 바뀌면 다시 만든다).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.rerank_retriever import N_CANDIDATES, _model  # noqa: E402

EMBED_MODEL = "intfloat/multilingual-e5-small"
_st = {}


def _load():
    if _st:
        return
    import random

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    chunks = json.loads((HERE / "chunks_clause.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    cache = HERE / "clause_emb.npy"
    if cache.exists() and np.load(cache).shape[0] == len(chunks):
        emb = np.load(cache)
    else:
        emb = model.encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True, batch_size=32)
        np.save(cache, emb)
    _st.update(chunks=chunks, model=model, emb=emb)


def candidates(questions, n):
    import numpy as np
    _load()
    q = _st["model"].encode(["query: " + x for x in questions], normalize_embeddings=True)
    sims = q @ _st["emb"].T
    out = []
    for row in sims:
        idx = np.argsort(-row, kind="stable")[:n]
        out.append([{"text": _st["chunks"][i]["text"][:500], "page": _st["chunks"][i]["page"]} for i in idx])
    return out


def search_dense(questions, k=5):
    return candidates(questions, k)


def search_many(questions, k=5):
    cands = candidates(questions, max(N_CANDIDATES, k))
    ce = _model()
    pairs = [(q, p["text"]) for q, plist in zip(questions, cands) for p in plist]
    scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    out, i = [], 0
    for plist in cands:
        sc = scores[i:i + len(plist)]
        i += len(plist)
        order = sorted(range(len(plist)), key=lambda j: -float(sc[j]))
        out.append([plist[j] for j in order[:k]])
    return out
