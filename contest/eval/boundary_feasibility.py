"""경계 구제 가능성 점검(호출 없음): 남은 실패 38문항에서
 (1) 어떤 청크 하나라도 정답 본문의 70%를 담는가(청킹 한계 여부)
 (2) 이웃 청크를 이은 500자 창 중 70%를 담는 것이 있는가(경계 구제 가능 여부)
를 센다. 특약이 지정된 질문은 해당 특약 쪽 범위 안에서만 본다.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.evaluate import load_clause_ranges  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
ranges = load_clause_ranges()
items = {}
for n, f in SETS.items():
    for it in json.loads((HERE / f).read_text(encoding="utf-8")):
        items[(n, it["qid"])] = it
fails = json.loads((CONTEST / "runs/run34_sonnet/fail_cases.json").read_text(encoding="utf-8"))


def join(a, b):
    for k in range(min(len(a), len(b), 150), 10, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return a + b


def windows(i):
    """청크 i 주변 이어붙인 텍스트에서 500자 창(25자 간격)."""
    lo, hi = max(0, i - 1), min(len(chunks), i + 2)
    t = chunks[lo]["text"]
    for j in range(lo + 1, hi):
        t = join(t, chunks[j]["text"])
    return [t[s:s + 500] for s in range(0, max(1, len(t) - 100), 25)]


rows = []
for c in fails:
    it = items[(c["set"], c["qid"])]
    g = it["gold_text"]
    sc = it.get("special_clause")
    cand = range(len(chunks))
    if sc:
        lo, hi = ranges[sc]
        cand = [i for i in cand if lo <= chunks[i]["page"] <= hi]
    cov = [(coverage(g, chunks[i]["text"][:500]), i) for i in cand]
    best, bi = max(cov)
    wbest = max(coverage(g, w) for w in windows(bi)) if best < 0.7 else best
    rows.append((c["set"], c["qid"], c["kind"], round(best, 2), round(wbest, 2)))
n_chunk_ok = sum(r[3] >= 0.7 for r in rows)
n_win_ok = sum(r[3] < 0.7 <= r[4] for r in rows)
print(f"실패 {len(rows)}문항 중 정답 70%를 담는 청크가 있음: {n_chunk_ok} / 없음(청킹 한계): {len(rows) - n_chunk_ok}")
print(f"  청킹 한계 {len(rows) - n_chunk_ok}문항 중 이웃을 이은 500자 창으로 70% 달성 가능: {n_win_ok}")
for r in rows:
    if r[3] < 0.7:
        print(" ", *r)
