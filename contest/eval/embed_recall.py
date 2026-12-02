"""1단계(후보 검색) 비교: 임베딩 모델별·혼합별로 후보 Top-K 안에 정답이 드는 비율(Recall@K)과 단독 MRR@5를 잰다.
실제 파이프라인과 같게 특약(줄임말 포함)이 감지되면 그 특약 쪽 범위 청크를 앞세운다.
혼합: RRF(순위 역수 합, k=60). BM25는 판정과 같은 글자 2-gram(eval/hybrid_retriever.py).
사용: python eval/embed_recall.py --device cpu
청크 임베딩 캐시: eval/embcmp_<모델>[_path].npy (git 제외)
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.path_index import _prefix  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json",
        "탑다운2": "eval_set_topdown2.json", "synth": "eval_set_synth.json"}
# (표시 이름, 모델, 위계 접두어 여부, 질의 접두어, 문서 접두어)
MODELS = [
    ("e5-small", "intfloat/multilingual-e5-small", False, "query: ", "passage: "),
    ("e5-small+위계", "intfloat/multilingual-e5-small", True, "query: ", "passage: "),
    ("e5-large", "intfloat/multilingual-e5-large", False, "query: ", "passage: "),
    ("bge-m3", "BAAI/bge-m3", False, "", ""),
    ("bge-m3+위계", "BAAI/bge-m3", True, "", ""),
    ("KURE-v1", "nlpai-lab/KURE-v1", False, "", ""),
    ("KURE-v1+위계", "nlpai-lab/KURE-v1", True, "", ""),
    ("arctic-ko", "dragonkue/snowflake-arctic-embed-l-v2.0-ko", False, "query: ", ""),
    ("arctic-ko+위계", "dragonkue/snowflake-arctic-embed-l-v2.0-ko", True, "query: ", ""),
]
KS = (5, 10, 30, 50)


def dense_scores(chunks, meta, questions_by_set, device):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    out, loaded = {}, {}
    for label, name, path, qp, pp in MODELS:
        if name not in loaded:
            loaded.clear()
            loaded[name] = SentenceTransformer(name, device=device)
            loaded[name].max_seq_length = min(loaded[name].max_seq_length or 512, 512)
        m = loaded[name]
        cache = HERE / ("embcmp_" + name.replace("/", "_") + ("_path" if path else "") + ".npy")
        if cache.exists() and np.load(cache).shape[0] == len(chunks):
            emb = np.load(cache)
        else:
            emb = m.encode([pp + (_prefix(x, "path") if path else "") + c["text"] for c, x in zip(chunks, meta)],
                           normalize_embeddings=True, batch_size=16)
            np.save(cache, emb)
        out[label] = {s: m.encode([qp + q for q in qs], normalize_embeddings=True) @ emb.T for s, qs in questions_by_set.items()}
        print(f"  {label} 점수 계산", flush=True)
    return out


def bm25_scores(questions_by_set):
    import numpy as np
    from eval import hybrid_retriever as h
    ix = h._index()
    out = {}
    for s, qs in questions_by_set.items():
        rows = []
        for q in qs:
            qc = set(h._tokens(q))
            row = []
            for i, d in enumerate(ix["docs"]):
                norm = h.K1 * (1 - h.B + h.B * ix["lens"][i] / ix["avg"])
                row.append(sum(ix["idf"][t] * d[t] * (h.K1 + 1) / (d[t] + norm) for t in qc if t in d))
            rows.append(row)
        out[s] = np.array(rows)
    return out


def ranks(score_row):
    import numpy as np
    order = np.argsort(-score_row, kind="stable")
    r = np.empty(len(order), dtype=float)
    r[order] = np.arange(1, len(order) + 1)
    return r


def evaluate_scores(label, scores, chunks, sets, ranges):
    import numpy as np
    line = [f"{label:<22}"]
    for s, items in sets.items():
        rec = {k: 0 for k in KS}
        mrr = 0.0
        for it, row in zip(items, scores[s]):
            order = list(np.argsort(-row, kind="stable"))
            secs = detect_fuzzy(it["question"])
            if secs:
                inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
                order = inside + [i for i in order if i not in set(inside)]
            ok = [passage_ok(it, {"text": chunks[i]["text"][:500], "page": chunks[i]["page"]}, ranges) for i in order[:max(KS)]]
            first = next((k + 1 for k, v in enumerate(ok) if v), None)
            for k in KS:
                rec[k] += bool(first and first <= k)
            mrr += 1 / first if first and first <= 5 else 0
        n = len(items)
        line.append(f"{s} " + "/".join(f"{rec[k] / n:.3f}" for k in KS) + f" mrr{mrr / n:.3f}")
    print(" | ".join(line), flush=True)


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    sets = {s: json.loads((HERE / f).read_text(encoding="utf-8")) for s, f in SETS.items()}
    qbs = {s: [i["question"] for i in items] for s, items in sets.items()}
    print(f"Recall@{'/'.join(map(str, KS))} (특약 범위 우선 적용) + 단독 MRR@5", flush=True)
    dense = dense_scores(chunks, meta, qbs, a.device)
    bm = bm25_scores(qbs)
    for label, sc in dense.items():
        evaluate_scores(label, sc, chunks, sets, ranges)
    evaluate_scores("BM25(2-gram)", bm, chunks, sets, ranges)

    def rrf(*mats):
        return {s: np.array([sum(1 / (60 + ranks(m[s][q])) for m in mats) for q in range(len(qbs[s]))]) for s in qbs}
    for label in dense:
        evaluate_scores(f"RRF {label}+BM25", rrf(dense[label], bm), chunks, sets, ranges)
    best = ["e5-small+위계", "bge-m3+위계", "KURE-v1+위계", "arctic-ko+위계"]
    evaluate_scores("RRF 위계 임베딩 4개", rrf(*[dense[b] for b in best]), chunks, sets, ranges)
    evaluate_scores("RRF 위계 임베딩 4개+BM25", rrf(*[dense[b] for b in best], bm), chunks, sets, ranges)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
