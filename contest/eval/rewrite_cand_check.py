"""run11 1단계: 재순위 없이 후보 Top-N 안에 정답이 들어오는 비율(포함률)을 질문 형태별로 비교한다.
형태: 원문 / 재작성만 / 원문+재작성 이어붙임 / 원문 후보 N + 재작성 후보 N 합집합. 임베딩은 원문(plain).
사용: python eval/rewrite_cand_check.py [--n 30]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["EMBED_VARIANT"] = "plain"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import path_index  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json", "탑다운2": "eval_set_topdown2.json"}


def has_gold(item, cands, ranges):
    return any(passage_ok(item, p, ranges) for p in cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rw = json.loads((HERE.parent / "runs" / "run11" / "rewrites.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    forms = ["원문", "재작성만", "이어붙임", "합집합(원문+재작성)"]
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        qs = [i["question"] for i in items]
        c_orig = path_index.search_many(qs, k=a.n)
        c_rw = path_index.search_many([rw[q] for q in qs], k=a.n)
        c_cat = path_index.search_many([q + " " + rw[q] for q in qs], k=a.n)
        hit = {f: 0 for f in forms}
        for it, o, r, c in zip(items, c_orig, c_rw, c_cat):
            hit["원문"] += has_gold(it, o, ranges)
            hit["재작성만"] += has_gold(it, r, ranges)
            hit["이어붙임"] += has_gold(it, c, ranges)
            hit["합집합(원문+재작성)"] += has_gold(it, o + r, ranges)
        n = len(items)
        print(f"{name}(n={n}) Top-{a.n} 포함률: " + " | ".join(f"{f} {hit[f] / n:.3f}" for f in forms), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
