"""본문 최대 길이 변형(run96 방식)을 synth에 적용했을 때의 참고 수치. 순위·5칸 구성은 run73과 같고 본문만 정확히 500자까지 채운다. CPU, 저장된 점수만."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
from eval.evaluate import load_clause_ranges, passage_ok
from eval.judge import coverage
from eval.v3_len import fill_max
from eval.v3_slot import prepare
ranges = load_clause_ranges()
R, _ = prepare("synth")
rank = lambda it, ps: next((i + 1 for i, p in enumerate(ps) if passage_ok(it, p, ranges)), None)
old, new, rows = {}, {}, {}
for r in R:
    t5 = r["t5"]
    n5 = [{"text": fill_max(p), "page": p["page"]} if p is not None else t for p, t in zip(r["src"], t5)]
    old[r["key"]], new[r["key"]] = rank(r["it"], t5), rank(r["it"], n5)
    rows[r["key"]] = (max(coverage(r["it"]["gold_text"], t["text"]) for t in t5), max(coverage(r["it"]["gold_text"], t["text"]) for t in n5))
n = len(R)
m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)
print(f"synth {n}문항 | run73 본문: Hit@1 {m(old)[0]:.3f} / Hit@5 {m(old)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → 최대 길이 본문: Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f}")
print(f"1위 고침 {sum(new[k] == 1 and old[k] != 1 for k in old)} / 깸 {sum(old[k] == 1 and new[k] != 1 for k in old)} | 5위 밖→안 {sum(old[k] is None and new[k] is not None for k in old)} / 5위 안→밖 {sum(old[k] is not None and new[k] is None for k in old)}")
for k in ("sy038", "sy123", "sy183", "sy245"):
    print(f"  {k}: 정답 순위 {old[k]} → {new[k]} | 5칸 본문의 정답 포함률 최대 {rows[k][0]:.2f} → {rows[k][1]:.2f}")
