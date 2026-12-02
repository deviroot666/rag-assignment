"""정답이 2위인 synth 문항을 원문 그대로 보여 준다(기준 = run99 순위, 정답 판정은 run106 본문). nano·base가 1위·2위 후보에 준 점수 포함. API·GPU 없음.
사용: python -m eval.v3_second [--n 5]  → runs/second_place.md"""
import argparse
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval.evaluate import load_clause_ranges, passage_ok
from eval.judge import coverage
from eval.v3_r75 import fill_piece, src_of, t_np
from eval.v3_tri import five, prep

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()
ranges = load_clause_ranges()
rows_out, total = [], 0
for key, q, it, rows, top, bsc in prep("synth"):
    b_of = {p["ci"]: s for p, s in zip(top, bsc)}
    n_of = {p["ci"]: p["score"] for p in top}
    n_rank = {p["ci"]: i + 1 for i, p in enumerate(top)}
    b_rank = {p["ci"]: i + 1 for i, p in enumerate(B.by_score(q, top, bsc))}
    t5 = five(q, rows, B.arrange_c(q, top, bsc))
    src = [src_of(t) for t in t5]
    body = [{"text": fill_piece({"ci": c}, t_np), "page": t["page"]} if c is not None else t for c, t in zip(src, t5)]
    rank = next((i + 1 for i, p in enumerate(body) if passage_ok(it, p, ranges)), None)
    if rank != 2:
        continue
    total += 1
    if len(rows_out) >= a.n:
        continue
    lead = "nano" if B.zgap([p["score"] for p in top]) >= B.zgap(bsc) else "base"
    s = [f"## {key} ({it.get('type', '')}, 정답 {it['page']}쪽, 지정 특약: {it.get('special_clause') or '없음'})", f"**질문**: {q}", f"**정답 근거 문장**: {it['gold_text']}",
         f"배치 c가 채택한 모델: {lead} (표준화 점수 차 nano {B.zgap([p['score'] for p in top]):.2f}, base {B.zgap(bsc):.2f})", ""]
    for i, nm in ((0, "1위 passage (오답)"), (1, "2위 passage (정답)")):
        c = src[i]
        sc = f"nano {n_of[c]:.3f} (nano 순위 {n_rank[c]}) / base {b_of[c]:.3f} (base 순위 {b_rank[c]})" if c in n_of else "상위 20개 밖(임베딩 1위 칸)"
        s += [f"**{nm}** — {t5[i]['page']}쪽, 위치 `{B._prefix(B.META[c], 'path').strip() if c is not None else '?'}`, 정답 포함률 {coverage(it['gold_text'], body[i]['text']):.2f} | {sc}", "", "> " + t5[i]["text"].replace("\n", " "), ""]
    rows_out.append("\n".join(s))
out = f"# 정답이 2위인 synth 문항 (run99 순위, 전체 {total}문항 중 앞 {len(rows_out)}개)\n\n" + "\n\n".join(rows_out) + "\n"
(CONTEST / "runs" / "second_place.md").write_text(out, encoding="utf-8")
print(out)
