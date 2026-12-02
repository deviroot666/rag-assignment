"""정답이 1위가 아닌 질문을 A/B로 나눠 분석한다 (재순위 점수 캐시 사용, 모델 재실행·외부 API 호출 없음).
분류(전체 후보 N개를 재순위한 순서 기준):
  1위   : 정답이 1위
  A     : 정답이 2~5위        → 순서 문제(재순위·점수 섞기로 개선 가능)
  B1    : 정답이 6위~N위      → 후보엔 있지만 재순위가 크게 밀어냄(재순위 문제)
  B2    : 후보 N개에 정답 없음 → 검색(recall) 문제, 재순위로는 못 고침
기대 이득: A를 모두 1위로 올리면 / A+B1을 모두 1위로 올리면 MRR@5가 얼마가 되는지(상한) 같이 보여준다.
사용: python eval/ab_analysis.py --cache runs/run19/rerank_cache.json [--n 50] [--mode fuzzy|plain] [--show 8] [--save runs/run19/ab.json]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import K, load_clause_ranges, passage_ok  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def full_order(item, row, n, mode):
    """질문 하나의 후보 전체 순위(재순위 점수순, fuzzy면 감지된 특약 범위를 앞세움)."""
    if mode == "plain":
        return sorted(row[:n], key=lambda p: -p["score"])
    return rerank_filtered(item["question"], row, n, k=n, detector=detect_fuzzy)


def classify(item, order, ranges):
    rank = next((r for r, p in enumerate(order, 1) if passage_ok(item, p, ranges)), None)
    if rank == 1:
        return "1위", rank
    if rank is None:
        return "B2", None
    return ("A" if rank <= K else "B1"), rank


def mrr_with(cats, fixed):
    """cats: [(분류, 순위)]. fixed에 든 분류는 1위로 올린다고 가정한 MRR@5."""
    s = 0.0
    for c, r in cats:
        if c == "1위" or c in fixed:
            s += 1.0
        elif c == "A":
            s += 1.0 / r
    return s / len(cats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(HERE.parent / "runs" / "run19" / "rerank_cache.json"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--mode", default="fuzzy", choices=["fuzzy", "plain"])
    ap.add_argument("--show", type=int, default=6, help="분류별로 보여줄 질문 수")
    ap.add_argument("--save", help="질문별 분류를 저장할 json")
    a = ap.parse_args()
    data = json.loads(Path(a.cache).read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    saved = {}
    tot = {"1위": 0, "A": 0, "B1": 0, "B2": 0}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        rows = data[name]
        cats, detail = [], []
        for it, row in zip(items, rows):
            order = full_order(it, row, a.n, a.mode)
            c, r = classify(it, order, ranges)
            cats.append((c, r))
            top1 = order[0]
            detail.append({"qid": it["qid"], "cat": c, "rank": r, "question": it["question"],
                           "type": it.get("type") or it.get("section"), "gold_page": it["page"],
                           "special_clause": it.get("special_clause"), "top1_page": top1["page"],
                           "top1_cov": round(coverage(it["gold_text"], top1["text"]), 2),
                           "gold_in_cands": [round(coverage(it["gold_text"], p["text"]), 2) for p in order[:5]]})
        n = len(items)
        cnt = {k: sum(1 for c, _ in cats if c == k) for k in tot}
        for k in tot:
            tot[k] += cnt[k]
        print(f"\n===== {name} (n={n}) | 현재 MRR@5 {mrr_with(cats, set()):.4f} =====")
        print("  " + " | ".join(f"{k} {cnt[k]}({cnt[k] / n:.0%})" for k in tot))
        print(f"  상한: A를 1위로 → {mrr_with(cats, {'A'}):.4f} | A+B1 → {mrr_with(cats, {'A', 'B1'}):.4f}"
              f" | 전부 → {mrr_with(cats, {'A', 'B1', 'B2'}):.4f}")
        for k in ("A", "B1", "B2"):
            sub = [d for d in detail if d["cat"] == k]
            for d in sub[:a.show]:
                sc = f" [특약:{d['special_clause']}]" if d["special_clause"] else ""
                print(f"   {k} {d['qid']}{sc} 순위={d['rank']} 정답쪽={d['gold_page']} 1위쪽={d['top1_page']} "
                      f"1위포함률={d['top1_cov']} | {d['question'][:60]}")
        saved[name] = detail
    n_all = sum(tot.values())
    print(f"\n===== 전체 (n={n_all}) =====\n  " + " | ".join(f"{k} {v}({v / n_all:.0%})" for k, v in tot.items()))
    if a.save:
        Path(a.save).write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        print("저장:", a.save)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
