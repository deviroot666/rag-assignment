"""P4 준비: nano 1위와 2위의 점수 차이가 작은 문항(API·GPU 없음).
- 자체 셋: 점수 차이가 작은 쪽(대회 60/250 = 24%에 해당하는 비율)과 나머지의 1위 정답률 비교
- 대회 질문(--contest run54): 점수 차이가 작은 순 60문항 id 목록과 차이 분포. 질문 원문은 파일에 쓰지 않고 id만 runs/<run>/gap60.json에 저장
점수는 KURE-nano 원점수(로짓)이고 특약 이름 제한 뒤의 1·2위 기준이다.
"""
import argparse, json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.evaluate import load_clause_ranges, passage_ok
from eval.rerank_embed_sweep import SETS
from eval.select5 import select5

ap = argparse.ArgumentParser()
ap.add_argument("--contest")
a = ap.parse_args()
ranges = load_clause_ranges()
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
files = {**SETS, "synth": "eval_set_synth_clean.json"}
rows_all = []
for name, f in files.items():
    for it, rows in zip(json.loads((HERE / f).read_text(encoding="utf-8")), data[name]):
        sc = {(p["text"], p["page"]): p["score"] for p in rows}
        od = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
        gap = sc[(od[0]["text"], od[0]["page"])] - sc[(od[1]["text"], od[1]["page"])]
        top = select5(it["question"], od, "base")
        r = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
        rows_all.append((gap, r, name))
rows_all.sort(key=lambda x: x[0])
n = len(rows_all)
k = round(n * 60 / 250)
def acc(part):
    return sum(r == 1 for _, r, _ in part) / len(part), sum(r is not None for _, r, _ in part) / len(part), sum((1 / r if r else 0) for _, r, _ in part) / len(part)
small, rest = rows_all[:k], rows_all[k:]
print(f"자체 셋 {n}문항: 점수 차이가 작은 {k}문항(24%) vs 나머지 {n - k}문항")
for label, part in (("차이 작은 문항", small), ("나머지", rest)):
    h1, h5, mrr = acc(part)
    print(f"  {label}: 1위 정답률 {h1:.3f} | Hit@5 {h5:.3f} | MRR@5 {mrr:.4f} | 점수 차이 범위 {part[0][0]:.2f} ~ {part[-1][0]:.2f}")
tot_wrong = sum(r != 1 for _, r, _ in rows_all)
print(f"  1위가 틀린 문항 {tot_wrong}개 중 차이 작은 쪽에 {sum(r != 1 for _, r, _ in small)}개 ({sum(r != 1 for _, r, _ in small) / tot_wrong:.0%})")
print("  차이 구간별 1위 정답률:", {f"{lo}~{hi}": f"{sum(r == 1 for g, r, _ in rows_all if lo <= g < hi)}/{sum(lo <= g < hi for g, _, _ in rows_all)}" for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 99))})
if a.contest:
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    sc_f = json.loads((CONTEST / "runs" / a.contest / "scores_contest.json").read_text(encoding="utf-8"))
    gaps = []
    for r in sc_f:
        rows = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"]} for c in r["cands"]]
        sc = {(p["text"], p["page"]): p["score"] for p in rows}
        od = rerank_filtered(r["question"], rows, len(rows), k=2, detector=detect_fuzzy)
        gaps.append((sc[(od[0]["text"], od[0]["page"])] - sc[(od[1]["text"], od[1]["page"])], r["id"]))
    gaps.sort()
    g = [x for x, _ in gaps]
    print(f"\n대회 250문항 점수 차이: 중앙값 {statistics.median(g):.2f}, 사분위 {statistics.quantiles(g, n=4)}, 구간별 문항 수",
          {f"{lo}~{hi}": sum(lo <= x < hi for x in g) for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 99))})
    print(f"차이가 작은 60문항: 차이 {gaps[0][0]:.3f} ~ {gaps[59][0]:.3f} | id: {[i for _, i in gaps[:60]]}")
    (CONTEST / "runs" / a.contest / "gap60.json").write_text(json.dumps([{"id": i, "gap": round(x, 4)} for x, i in gaps[:60]]), encoding="utf-8")
