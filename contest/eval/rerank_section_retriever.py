"""run03: run02(bge-reranker 재순위)에서 재순위 입력에만 '[약관/특약명]' 접두어를 붙인다.
- 같은 문구(해지, 지급 등)가 여러 특약에 반복돼, 청크만 보면 어느 특약인지 모호한 문제를 줄이려는 것.
- 접두어는 policy.pdf의 구조(clause_map.json의 쪽 범위)에서만 만들고, 질문은 보지 않는다.
- 제출하는 구간 본문은 원문 그대로(접두어를 붙이지 않아 500자 예산을 쓰지 않는다).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import baseline_retriever  # noqa: E402
from eval.rerank_retriever import _model, N_CANDIDATES  # noqa: E402

_SECTIONS = json.loads((Path(__file__).resolve().parent / "clause_map.json").read_text(encoding="utf-8"))["sections"]


def section_name(page):
    for s in _SECTIONS:
        if s["start"] <= page <= s["end"]:
            return s["name"]
    return ""


def search_many(questions, k=5):
    cands = baseline_retriever.search_many(questions, k=max(N_CANDIDATES, k))
    ce = _model()
    pairs = [(q, f"[{section_name(p['page'])}]\n{p['text']}") for q, plist in zip(questions, cands) for p in plist]
    scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    out, i = [], 0
    for plist in cands:
        sc = scores[i:i + len(plist)]
        i += len(plist)
        order = sorted(range(len(plist)), key=lambda j: -float(sc[j]))
        out.append([plist[j] for j in order[:k]])
    return out
