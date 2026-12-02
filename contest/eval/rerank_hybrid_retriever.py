"""run04: 후보를 벡터+BM25(RRF) 상위 30개로 만든 뒤 bge-reranker-v2-m3로 재순위한다 (run02에서 후보 생성만 바꿈)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import hybrid_retriever  # noqa: E402
from eval.rerank_retriever import _model, N_CANDIDATES  # noqa: E402


def search_many(questions, k=5):
    cands = hybrid_retriever.search_many(questions, k=k, pool=N_CANDIDATES)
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
