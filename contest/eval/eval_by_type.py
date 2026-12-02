"""질문 유형별 점수. 사용: python eval/eval_by_type.py --set eval_set_topdown2.json --retriever 모듈:함수 [--save runs/run02/by_type_td2.json]"""
import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval_set_topdown2.json")
    ap.add_argument("--retriever", default="eval.baseline_retriever:search_many")
    ap.add_argument("--save")
    a = ap.parse_args()
    mod, fn = a.retriever.split(":")
    search = getattr(importlib.import_module(mod), fn)
    items = json.loads((HERE / a.set).read_text(encoding="utf-8"))
    ret = normalize_retrieved(search([i["question"] for i in items], k=5), load_text_to_page())
    metrics, details = evaluate(items, ret, load_clause_ranges())
    by = defaultdict(list)
    for it, d in zip(items, details):
        by[it["type"]].append(d["rank"])
    print(f"전체 MRR@5 {metrics['MRR@5']:.4f} Hit@1 {metrics['Hit@1']:.3f} Hit@5 {metrics['Hit@5']:.3f} (n={metrics['n']})")
    res = {}
    for t, ranks in by.items():
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        h1, h5 = sum(r == 1 for r in ranks) / len(ranks), sum(bool(r) for r in ranks) / len(ranks)
        res[t] = {"n": len(ranks), "MRR@5": mrr, "Hit@1": h1, "Hit@5": h5, "ranks": ranks}
        print(f"{t:<10} n={len(ranks)} MRR@5 {mrr:.4f} Hit@1 {h1:.2f} Hit@5 {h5:.2f} 순위 {ranks}")
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps({"overall": metrics, "by_type": res}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
