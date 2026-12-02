"""run04 후보 검색: 벡터 검색(e5) + BM25(문자 2-gram)를 RRF로 합친다.
- BM25는 policy.pdf에서 만든 청크(eval/chunks_baseline.json)만 색인한다. 질문은 보지 않는다.
- 토큰은 판정 방식과 같은 문자 2-gram(정규화 후 공백·문장부호 제거)이다.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import baseline_retriever  # noqa: E402
from eval.judge import bigrams  # noqa: E402

HERE = Path(__file__).resolve().parent
K1, B, RRF_K = 1.5, 0.75, 60
_idx = {}


def _tokens(text):
    return list(bigrams(text).elements()) if isinstance(bigrams(text), Counter) else list(bigrams(text))


def _index():
    if "chunks" not in _idx:
        chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
        docs = [Counter(_tokens(c["text"])) for c in chunks]
        df = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        lens = [sum(d.values()) for d in docs]
        _idx.update(chunks=chunks, docs=docs, lens=lens, avg=sum(lens) / n,
                    idf={t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()})
    return _idx


def bm25_search(question, k):
    ix = _index()
    q = Counter(_tokens(question))
    scores = []
    for i, d in enumerate(ix["docs"]):
        s = 0.0
        norm = K1 * (1 - B + B * ix["lens"][i] / ix["avg"])
        for t in q:
            f = d.get(t)
            if f:
                s += ix["idf"][t] * f * (K1 + 1) / (f + norm)
        scores.append(s)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"text": ix["chunks"][i]["text"], "page": ix["chunks"][i]["page"]} for i in order]


def search_many(questions, k=5, pool=30):
    dense = baseline_retriever.search_many(questions, k=pool)
    out = []
    for q, dl in zip(questions, dense):
        score, item = Counter(), {}
        for lst in (dl, bm25_search(q, pool)):
            for r, p in enumerate(lst):
                score[p["text"]] += 1.0 / (RRF_K + r + 1)
                item.setdefault(p["text"], p)
        ranked = sorted(score, key=lambda t: -score[t])[:max(k, pool)]
        out.append([item[t] for t in ranked])
    return out
