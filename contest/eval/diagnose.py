"""진단: 정답 passage가 Top-k 안에 있는지(Recall@k)와 처음 정답 순위 분포를 잰다.
Top-5에는 없지만 Top-20·50에는 있으면 병목은 '순위'(재순위로 해결), 없으면 '임베딩·청킹'이다.
사용: python eval/diagnose.py [--retriever 모듈:함수] [--kmax 50] [--save runs/run01]
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import load_clause_ranges, load_text_to_page, normalize_retrieved, passage_ok  # noqa: E402

KS = [1, 3, 5, 10, 20, 30, 50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="eval.baseline_retriever:search_many")
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--sets", nargs="*", default=["eval_set.json", "eval_set_topdown.json"])
    ap.add_argument("--save")
    a = ap.parse_args()
    mod, fn = a.retriever.split(":")
    search = getattr(importlib.import_module(mod), fn)
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    result = {}
    for fname in a.sets:
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        ret = normalize_retrieved(search([i["question"] for i in items], k=a.kmax), t2p)
        ranks = []
        for item, passages in zip(items, ret):
            r = next((n for n, p in enumerate(passages, 1) if passage_ok(item, p, ranges)), None)
            ranks.append(r)
        rec = {k: sum(1 for r in ranks if r and r <= k) / len(items) for k in KS}
        mid = [items[i]["qid"] for i, r in enumerate(ranks) if r and r > 5]
        never = [items[i]["qid"] for i, r in enumerate(ranks) if r is None]
        result[fname] = {"n": len(items), "recall": rec, "rank6_to_kmax": mid, "never": never,
                         "ranks": dict(zip([i["qid"] for i in items], ranks))}
        print(f"\n== {fname} (n={len(items)}) ==")
        print("Recall@k: " + " | ".join(f"@{k} {v:.3f}" for k, v in rec.items()))
        print(f"Top-5 밖이지만 Top-{a.kmax} 안: {len(mid)}개 {mid}")
        print(f"Top-{a.kmax}에도 없음: {len(never)}개 {never}")
    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "diagnose.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
