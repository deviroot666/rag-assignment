"""MRR@5 상한 분석: run20 후보 50개 + Sonnet 재순위(runs/run34_sonnet/llm_rank.json)로, 세트별 한계와 남은 실패 원인을 본다.
상한 = 정답이 후보 안에 있는 비율(완벽한 재순위기를 가정). 실패는 Sonnet 1등이 정답이 아닌 질문이다. 호출 없음.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

data = json.loads((CONTEST / "runs/run20/rerank_cache.json").read_text(encoding="utf-8"))
llm = json.loads((CONTEST / "runs/run34_sonnet/llm_rank.json").read_text(encoding="utf-8"))
ranges = load_clause_ranges()
cases = []
for name, f in SETS.items():
    items = json.loads((HERE / f).read_text(encoding="utf-8"))
    n = len(items)
    o50 = o10 = mrr = top1 = 0
    for it, rows in zip(items, data[name]):
        order = rerank_filtered(it["question"], rows, len(rows), k=len(rows), detector=detect_fuzzy)
        ok = [passage_ok(it, p, ranges) for p in order]
        o50 += any(ok)
        o10 += any(ok[:10])
        top = order[:10]
        hr = [x - 1 for x in dict.fromkeys(llm["10|" + it["question"]]) if 1 <= x <= len(top)][:5]
        final = hr + [j for j in range(len(top)) if j not in hr]
        rank = next((r for r, j in enumerate(final[:5], 1) if ok[j]), None)
        mrr += 1 / rank if rank else 0
        top1 += rank == 1
        if rank != 1:
            kind = "후보50누락" if not any(ok) else "후보10누락" if not any(ok[:10]) else f"Top5밖/없음" if rank is None else f"{rank}위"
            p1 = top[final[0]]
            cases.append({"set": name, "qid": it["qid"], "kind": kind, "q": it["question"], "gold": it["gold_text"][:150],
                          "gold_page": it["page"], "top1_page": p1["page"], "top1": p1["text"][:150],
                          "top1_cov": round(coverage(it["gold_text"], p1["text"]), 2), "special": it.get("special_clause")})
    print(f"{name:6} n={n:3} 상한(후보50) {o50 / n:.3f} | 후보10 {o10 / n:.3f} | Sonnet MRR {mrr / n:.4f} Hit@1 {top1 / n:.3f} | 남은 실패 {n - top1}문항")
json.dump(cases, open(CONTEST / "runs/run34_sonnet/fail_cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
from collections import Counter
print(Counter(c["kind"] for c in cases))
cov = [c["top1_cov"] for c in cases if c["kind"] not in ("후보50누락", "후보10누락")]
print("Sonnet 1등이 정답 본문을 얼마나 담는지(coverage, 0.7↑면 정답) 분포:", sorted(cov))
