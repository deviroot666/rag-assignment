"""실패 분석: run 재순위 캐시(rerank_cache.json)로 평가셋별 Top-1 실패를 원인별로 나눈다. 모델 호출·GPU 없음.
원인(질문마다 하나):
  정답1위    : 1등이 정답
  특약혼동   : 1등 본문이 정답 본문과 같지만(2-gram 포함 0.7↑) 특약 범위가 달라 오답 (같은 조문 반복)
  내용혼동   : 1등이 다른 내용 (정답은 Top-5 안 2~5등)
  Top5밖     : 정답이 후보 안에 있으나 6등 이후
  후보누락   : 정답이 후보 N개 안에 없음
사용: python eval/fail_analysis.py [--src run20] [--out runs/run32/fail_cases.json]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.judge import is_correct  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run20")
    ap.add_argument("--out", default="runs/run32/fail_cases.json")
    a = ap.parse_args()
    data = json.loads((CONTEST / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    cases, total = [], Counter()
    by_kind = defaultdict(Counter)
    for name, f in SETS.items():
        items = json.loads((HERE / f).read_text(encoding="utf-8"))
        cnt = Counter()
        for it, rows in zip(items, data[name]):
            order = rerank_filtered(it["question"], rows, len(rows), k=len(rows), detector=detect_fuzzy)
            rank = next((r for r, p in enumerate(order, 1) if passage_ok(it, p, ranges)), None)
            if rank == 1:
                cause = "정답1위"
            elif rank is None:
                cause = "후보누락"
            elif rank > 5:
                cause = "Top5밖"
            else:
                top = order[0]
                cause = "특약혼동" if is_correct(it["gold_text"], top["text"]) else "내용혼동"
            cnt[cause] += 1
            kind = ("특약지정" if it.get("special_clause") else "특약미지정") + ("/" + str(it.get("kind")) if it.get("kind") else "")
            by_kind[(name, kind)][cause] += 1
            if cause != "정답1위":
                cases.append({"set": name, "qid": it["qid"], "cause": cause, "rank": rank, "question": it["question"],
                              "gold_page": it["page"], "special_clause": it.get("special_clause"), "type": it.get("type") or it.get("section"),
                              "top1_page": order[0]["page"], "top1_text": order[0]["text"][:200], "gold_text": it["gold_text"][:200]})
        total.update(cnt)
        n = len(items)
        print(f"{name:6} n={n:3} " + " ".join(f"{c} {cnt[c]}({cnt[c] / n:.0%})" for c in ["정답1위", "특약혼동", "내용혼동", "Top5밖", "후보누락"]))
    n = sum(total.values())
    print(f"전체  n={n} " + " ".join(f"{c} {total[c]}({total[c] / n:.0%})" for c in ["정답1위", "특약혼동", "내용혼동", "Top5밖", "후보누락"]))
    print("\n세트/질문 종류별 (정답1위 / 특약혼동 / 내용혼동 / Top5밖 / 후보누락)")
    for (name, kind), c in sorted(by_kind.items()):
        print(f"{name:6} {kind:18} " + " / ".join(str(c[x]) for x in ["정답1위", "특약혼동", "내용혼동", "Top5밖", "후보누락"]))
    out = CONTEST / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print("실패 사례 저장:", out, len(cases))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
