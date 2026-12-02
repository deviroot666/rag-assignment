"""재순위기 비교(자체 셋, API 호출 없음). 후보는 run35(bge-m3 N=100)이고 본문은 기호 정리 + 앞뒤 균등 채움이다. synth는 기호 제거 정답(eval_set_synth_clean.json)으로 채점한다.
 a. KURE 순위(현재)  b. bge-reranker-v2-m3 순위(위계 접두어 입력)  c. a+b RRF  d. c + BM25(위계 접두어 색인, 글자 2-gram) RRF
범위(--scope): top10 = KURE 상위 10개만 다시 매김(대회 제출 파일 run46·48과 같은 조건) / n50 = 임베딩 상위 50개 / n100 = 후보 100개 전체
지표 순서 MRR@5 / Hit@5 / Hit@1. --dedup 0.8이면 중복 교체도 적용.
사용: python -m eval.rerank_cmp --scope top10 [--dedup 0.8]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import build_top5  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
K = 60


def rank_of(vals):
    """점수 목록 → 위치별 순위(1부터, 높은 점수가 1위)."""
    order = sorted(range(len(vals)), key=lambda j: -vals[j])
    r = [0] * len(vals)
    for k, j in enumerate(order):
        r[j] = k + 1
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="top10", choices=["top10", "n50", "n100"])
    ap.add_argument("--dedup", type=float)
    a = ap.parse_args()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    bge = json.loads((CONTEST / "runs/run49_bge/bge_scores.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    from eval.hybrid_weighted_exp import bm25_matrix
    path_txt = [_prefix(m, "path") + c["text"] for c, m in zip(chunks, meta)]
    res = {k: {} for k in "abcd"}
    ranks_syn = {k: [] for k in "abcd"}
    miss = 0
    for name, items in sets.items():
        bm = bm25_matrix(path_txt, [it["question"] for it in items])
        rets = {k: [] for k in "abcd"}
        for qi, (it, rows) in enumerate(zip(items, data[name])):
            q = it["question"]
            if a.scope == "top10":
                keep = {(p["text"], p["page"]) for p in rerank_filtered(q, rows, len(rows), k=10, detector=detect_fuzzy)}
                sub = [p for p in rows if (p["text"], p["page"]) in keep]
            elif a.scope == "n50":
                sub = [p for p in rows if p["emb_rank"] <= 50]
            else:
                sub = rows
            sb = [bge[name][qi].get(str(p["ci"])) for p in sub]
            miss += sum(x is None for x in sb)
            sub = [p for p, x in zip(sub, sb) if x is not None]
            sb = [x for x in sb if x is not None]
            rk = rank_of([p["score"] for p in sub])
            rb = rank_of(sb)
            rm = rank_of([float(bm[qi][p["ci"]]) for p in sub])
            score = {"a": [p["score"] for p in sub], "b": sb,
                     "c": [1 / (K + x) + 1 / (K + y) for x, y in zip(rk, rb)],
                     "d": [1 / (K + x) + 1 / (K + y) + 1 / (K + z) for x, y, z in zip(rk, rb, rm)]}
            for k, sc in score.items():
                rws = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(sub, sc)]
                od = rerank_filtered(q, rws, len(rws), k=10, detector=detect_fuzzy)
                top, _ = build_top5(q, od, "both", True, a.dedup)
                rets[k].append(top)
                if name == "synth":
                    ranks_syn[k].append(next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None))
        for k in "abcd":
            m, _ = evaluate(items, normalize_retrieved(rets[k], {}), ranges)
            res[k][name] = (m["MRR@5"], m["Hit@5"], m["Hit@1"], len(items))
    label = {"a": "a KURE", "b": "b bge-v2-m3", "c": "c KURE+bge RRF", "d": "d c+BM25 RRF"}
    print(f"범위 {a.scope} | 중복 교체 {a.dedup} | bge 점수 없는 후보 {miss}개 제외 | 지표 MRR@5/Hit@5/Hit@1 (synth는 기호 제거 정답)")
    for k in "abcd":
        dev = sum(res[k][n][0] * res[k][n][3] for n in DEV) / sum(res[k][n][3] for n in DEV)
        c = Counter("6+" if r is None else r for r in ranks_syn[k])
        print(f"{label[k]:16} " + " | ".join(f"{n} {v[0]:.4f}/{v[1]:.3f}/{v[2]:.3f}" for n, v in res[k].items())
              + f" | 개발셋 가중 {dev:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}")


if __name__ == "__main__":
    main()
