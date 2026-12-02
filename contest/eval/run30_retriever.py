"""run30 제출용 검색: doc2query 붙인 위계 임베딩(e5-small, EXPAND_VARIANT) Top-30 → bge-reranker-v2-m3 재순위 → 특약 이름 제한.
run10_retriever와 같은 순서이고 후보 임베딩만 expand_index로 바꾼 것. 재순위 입력과 제출 본문은 원문.
사용: EXPAND_VARIANT=both RERANK_DEVICE=cuda python eval/run_all.py --run run30 --retriever eval.run30_retriever:search_many
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import expand_index  # noqa: E402
from eval.clause_filter import rerank_filtered  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402

N = 30


def search_many(questions, k=5):
    cands = expand_index.search_many(questions, k=N)
    ce = _model()
    pairs = [(q, p["text"]) for q, pl in zip(questions, cands) for p in pl]
    sc = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    out, i = [], 0
    for q, pl in zip(questions, cands):
        row = [{**p, "score": float(sc[i + j])} for j, p in enumerate(pl)]
        i += len(pl)
        out.append(rerank_filtered(q, row, N, k=k))
    return out
