"""같은 prompt_ver의 반복 실행을 세트별로 평균±표준편차로 묶는다: python eval/aggregate.py v8-rep"""
import csv
import statistics as st
import sys
from pathlib import Path

rows = list(csv.DictReader(open(Path(__file__).parent / "results" / "history.csv", encoding="utf-8-sig")))
ver = sys.argv[1]
cols = ["all_pass", "status_ok", "page_ok", "fact_ok", "faithfulness_avg", "completeness_avg", "latency_avg_s", "cost_per_turn_usd"]
for s in ("dev", "holdout", "holdout2"):
    g = [r for r in rows if r["prompt_ver"] == ver and r["set"] == s]
    if not g:
        continue
    print(f"[{s}] {len(g)}회, 턴 {g[0]['turns']}")
    for c in cols:
        v = [float(r[c]) for r in g if r[c] != ""]
        sd = st.stdev(v) if len(v) > 1 else 0
        print(f"  {c}: {st.mean(v):.3f} ± {sd:.3f}  (최소 {min(v)}, 최대 {max(v)})")
