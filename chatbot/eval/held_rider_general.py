"""held_rider_general_cite: 정답 쪽이 전부 비특약(주계약·안내·별첨) 쪽인 턴에서 가입 특약 쪽을 하나라도 인용한 회차 비율.
detail.csv 재집계(재실행 없음). 사용: python eval/held_rider_general.py v9-cx1 v10-cx2b"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import retriever, tools
R = Path(__file__).resolve().parent / "results"
SETS = {"dev": "scenarios.json", "holdout": "scenarios_holdout.json", "holdout2": "scenarios_holdout2.json"}
cust = {}
for st, f in SETS.items():
    for sc in json.load(open(R.parent / f, encoding="utf-8"))["scenarios"]:
        cust[(st, sc["id"])] = sc["customer"]
hist = {r["run_id"]: r for r in csv.DictReader(open(R / "history.csv", encoding="utf-8-sig"))}
detail = list(csv.DictReader(open(R / "detail.csv", encoding="utf-8-sig")))
for ver in sys.argv[1:]:
    runs = {k: v["set"].split("+")[0] for k, v in hist.items() if v["prompt_ver"] == ver}
    agg = defaultdict(lambda: [0, 0])
    tids = defaultdict(set)
    for r in detail:
        st = runs.get(r["run_id"])
        if not st or r["expected_pages"] == "":
            continue
        exp = [int(x) for x in r["expected_pages"].split(",")]
        if any(retriever.section_of(p) not in tools.GENERAL_SECTIONS for p in exp):
            continue
        c = tools.CONTRACTS.get(cust[(st, r["scenario"])])
        if not c:
            continue  # 계약 없는 시나리오는 가입 특약이 없어 제외
        held = set(c["riders"])
        cited = [int(x) for x in r["cited_pages"].split(",") if x]
        agg[st][1] += 1
        tids[st].add((r['scenario'], r['turn']))
        agg[st][0] += any(retriever.section_of(p) in held for p in cited)
    for st in SETS:
        n, d = agg[st]
        print(f"{ver}\t{st}\t{n}/{d}\t{n/d:.3f}" if d else f"{ver}\t{st}\t-")
