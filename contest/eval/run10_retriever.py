"""run10 filter 제출용 검색: 위계 임베딩(e5-small, EMBED_VARIANT=path) Top-30 → bge-reranker-v2-m3 재순위 → 특약 이름 제한(clause_filter).
rerank_path_sweep.py의 filter 채점과 같은 순서. 재순위 장치는 RERANK_DEVICE(cpu 기본, cuda는 점수 동일 확인됨: eval/gpu_check.py).
사용: RERANK_DEVICE=cuda python eval/make_submission.py --run run10 --retriever eval.run10_retriever:search_many
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["EMBED_VARIANT"] = "path"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import path_index  # noqa: E402
from eval.clause_filter import rerank_filtered  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402

N = 30


def search_many(questions, k=5):
    cands = path_index.search_many(questions, k=N)
    ce = _model()
    pairs = [(q, p["text"]) for q, pl in zip(questions, cands) for p in pl]
    sc = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    out, i = [], 0
    for q, pl in zip(questions, cands):
        row = [{**p, "score": float(sc[i + j])} for j, p in enumerate(pl)]
        i += len(pl)
        out.append(rerank_filtered(q, row, N, k=k))
    return out
