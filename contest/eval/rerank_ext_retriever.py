"""run08: 후보 구간을 이웃 붙이기(500자 채움)한 본문으로 만든 뒤 재순위한다. 재순위 모델이 제출될 본문과 같은 글을 보고 점수를 매긴다.
run02에서 바뀐 것: 재순위 입력 = 이웃을 붙인 구간, 최종 제출 본문도 같은 확장 본문.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import baseline_retriever  # noqa: E402
from eval.neighbor import extend  # noqa: E402
from eval.rerank_retriever import N_CANDIDATES, _model  # noqa: E402


def search_many(questions, k=5):
    cands = baseline_retriever.search_many(questions, k=max(N_CANDIDATES, k))
    cands = [[{**p, "text": extend(p["text"])} for p in pl] for pl in cands]
    ce = _model()
    pairs = [(q, p["text"]) for q, pl in zip(questions, cands) for p in pl]
    scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    out, i = [], 0
    for pl in cands:
        sc = scores[i:i + len(pl)]
        i += len(pl)
        order = sorted(range(len(pl)), key=lambda j: -float(sc[j]))
        out.append([pl[j] for j in order[:k]])
    return out
