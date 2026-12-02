"""Prefix cache 측정: 같은 세션에서 여러 턴을 돌리며 단계별 cache hit 비율을 기록한다.
python eval/cache_check.py  -> eval/results/cache.csv (단계별 입력 토큰, 캐시 읽기/쓰기, hit 비율, 절감 비용 추정)
"""
import csv
import os
import sys
import uuid
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pipeline  # noqa: E402
import retriever  # noqa: E402

QUESTIONS = ["임플란트는 연간 몇 개까지 지급돼요?", "2년 지나면요?", "틀니는요?", "스케일링은 보장돼요?", "보험금 청구 서류는요?", "청약철회는 언제까지예요?"]
# Haiku 5.5 단가(USD/백만 토큰). 캐시 읽기는 입력의 10%, 쓰기는 125%로 계산한다 (platform.claude.com 가격표 기준 비율)
PRICE_IN = 1.0


def main():
    os.environ["CACHE_SALT"] = uuid.uuid4().hex[:8]  # 이전 실행의 캐시가 남아 있지 않게 새 prefix로 시작(cold)
    retriever.warmup()
    session = {"state": pipeline.new_session_state(), "memory": []}
    agg = defaultdict(lambda: {"calls": 0, "in": 0, "cache_read": 0, "cache_write": 0})
    for q in QUESTIONS:
        r = pipeline.run_turn(session, q, "C001")
        for t in r["trace"]:
            a = agg[t["stage"]]
            a["calls"] += 1
            a["in"] += t["in"]
            a["cache_read"] += t["cache_read"]
            a["cache_write"] += t["cache_write"]
        print(q, "->", r["status"], r["latency"], "s", flush=True)
    rows = []
    for stage, a in sorted(agg.items()):
        total = a["in"] + a["cache_read"] + a["cache_write"]
        cost_nocache = total * PRICE_IN / 1e6
        cost = (a["in"] + 0.1 * a["cache_read"] + 1.25 * a["cache_write"]) * PRICE_IN / 1e6
        rows.append({"stage": stage, "calls": a["calls"], "input_tokens": a["in"], "cache_read": a["cache_read"],
                     "cache_write": a["cache_write"], "hit_rate": round(a["cache_read"] / total, 3) if total else 0,
                     "input_cost_saved_pct": round(100 * (1 - cost / cost_nocache), 1) if cost_nocache else 0})
    tot = {k: sum(r[k] for r in rows) for k in ("input_tokens", "cache_read", "cache_write")}
    allt = sum(tot.values())
    print("\n단계별 hit 비율")
    for r in rows:
        print(r)
    print("전체 hit 비율:", round(tot["cache_read"] / allt, 3))
    out = HERE / "results" / "cache.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("저장:", out)


if __name__ == "__main__":
    main()
