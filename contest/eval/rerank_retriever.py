"""2단계 검색: baseline 벡터 검색으로 후보 N개 -> cross-encoder(bge-reranker-v2-m3)로 재순위 -> Top-k.
run02 후보. 모델은 처음 실행할 때 Hugging Face에서 내려받는다(약 2.3GB).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import baseline_retriever  # noqa: E402

MODEL = "BAAI/bge-reranker-v2-m3"
N_CANDIDATES = int(os.environ.get("RERANK_N", "30"))
_ce = {}


def _model():
    if "m" not in _ce:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        # 기본은 CPU(run02 기준). RERANK_DEVICE=cuda 로 GPU 사용 (점수 재현 확인 뒤에만 쓴다)
        _ce["m"] = CrossEncoder(MODEL, device=os.environ.get("RERANK_DEVICE", "cpu"), max_length=512)
    return _ce["m"]


def search_many(questions, k=5):
    cands = baseline_retriever.search_many(questions, k=max(N_CANDIDATES, k))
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
