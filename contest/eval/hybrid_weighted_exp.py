"""run21: 후보 검색에서 BM25에 위계 접두어를 넣고, RRF 대신 정규화 가중합으로 벡터와 섞는다(1단계 Recall 비교).
- 벡터: BAAI/bge-m3 + 위계 접두어(청크 임베딩 캐시 eval/embcmp_BAAI_bge-m3_path.npy 재사용)
- BM25: 글자 2-gram. 색인 본문을 원문(plain)과 `[위계] + 원문`(path)으로 나눠 비교
- 섞기: 질문별 min-max 정규화 후 alpha*벡터 + (1-alpha)*BM25 (alpha 1.0이면 벡터 단독), RRF 기준선도 같이 출력
- 출력: 셋별 Recall@5/10/30/50 + 단독 MRR@5 (특약 범위 우선 적용, embed_recall.py와 같은 채점)
사용: python eval/hybrid_weighted_exp.py [--device cuda]
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import hybrid_retriever as h  # noqa: E402
from eval.embed_recall import SETS, evaluate_scores, ranks  # noqa: E402
from eval.evaluate import load_clause_ranges  # noqa: E402
from eval.path_index import _prefix  # noqa: E402


def bm25_matrix(texts, questions):
    import numpy as np
    docs = [Counter(h._tokens(t)) for t in texts]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    lens = [sum(d.values()) for d in docs]
    avg = sum(lens) / n
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    out = []
    for q in questions:
        qc = set(h._tokens(q))
        row = []
        for i, d in enumerate(docs):
            norm = h.K1 * (1 - h.B + h.B * lens[i] / avg)
            row.append(sum(idf[t] * d[t] * (h.K1 + 1) / (d[t] + norm) for t in qc if t in d))
        out.append(row)
    return np.array(out)


def minmax(m):
    lo, hi = m.min(axis=1, keepdims=True), m.max(axis=1, keepdims=True)
    return (m - lo) / (hi - lo + 1e-9)


def main():
    import numpy as np
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    a = ap.parse_args()
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    sets = {s: json.loads((HERE / f).read_text(encoding="utf-8")) for s, f in SETS.items()}
    qbs = {s: [i["question"] for i in items] for s, items in sets.items()}
    emb = np.load(HERE / "embcmp_BAAI_bge-m3_path.npy")
    assert emb.shape[0] == len(chunks)
    model = SentenceTransformer("BAAI/bge-m3", device=a.device)
    dense = {s: model.encode(qs, normalize_embeddings=True) @ emb.T for s, qs in qbs.items()}
    plain_txt = [c["text"] for c in chunks]
    path_txt = [_prefix(m, "path") + c["text"] for c, m in zip(chunks, meta)]
    bm = {"plain": {s: bm25_matrix(plain_txt, qs) for s, qs in qbs.items()},
          "path": {s: bm25_matrix(path_txt, qs) for s, qs in qbs.items()}}
    print("Recall@5/10/30/50 + 단독 MRR@5 (특약 범위 우선)", flush=True)
    evaluate_scores("bge-m3+위계 단독", dense, chunks, sets, ranges)
    for kind in ("plain", "path"):
        evaluate_scores(f"BM25 {kind}", bm[kind], chunks, sets, ranges)
        rrf = {s: np.array([1 / (60 + ranks(dense[s][q])) + 1 / (60 + ranks(bm[kind][s][q])) for q in range(len(qbs[s]))]) for s in qbs}
        evaluate_scores(f"RRF dense+BM25 {kind}", rrf, chunks, sets, ranges)
        for al in a.alphas:
            if al == 1.0:
                continue
            ws = {s: al * minmax(dense[s]) + (1 - al) * minmax(bm[kind][s]) for s in qbs}
            evaluate_scores(f"가중합 {kind} a={al}", ws, chunks, sets, ranges)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
