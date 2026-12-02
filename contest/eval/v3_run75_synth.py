"""run75 설정(전체 청크 nano 점수 + 배치 c)을 synth에 적용해 run73 대비 고침/깸을 낸다. runs/synth_full/full_scores.jsonl(242문항)이 있어야 한다. base 점수가 없는 쌍만 GPU로 계산."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import run_config
from eval.evaluate import load_clause_ranges, passage_ok
from eval.v3_judge import build, ranks_of
ranges = load_clause_ranges()
base = ranks_of(build("synth"), ranges)
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)
out = {}
for name, cfg in (("run68 방식(전체 청크 점수, nano 순서 + 임베딩 1위)", {"scores": "run68"}), ("run75 방식(전체 청크 점수 + 배치 c)", {"scores": "run68", "arr": "c"})):
    r = {k: rank(it, t5) for k, _, it, t5 in run_config("synth", cfg)}
    n = len(r)
    fix = sum(r[k] == 1 and base[k] != 1 for k in r)
    brk = sum(base[k] == 1 and r[k] != 1 for k in r)
    h5f = sum(base[k] is None and r[k] is not None for k in r)
    h5b = sum(base[k] is not None and r[k] is None for k in r)
    m = (sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n)
    out[name] = dict(n=n, hit1=m[0], hit5=m[1], mrr=m[2], fix=fix, brk=brk, h5_in=h5f, h5_out=h5b)
    print(f"{name} (n={n}): Hit@1 {m[0]:.3f} / Hit@5 {m[1]:.3f} / MRR@5 {m[2]:.4f} | run73 대비 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | 5위 밖→안 {h5f}, 5위 안→밖 {h5b}", flush=True)
nb = len(base)
print(f"기준 run73 (n={nb}): Hit@1 {sum(v == 1 for v in base.values()) / nb:.3f} / Hit@5 {sum(v is not None for v in base.values()) / nb:.3f} / MRR@5 {sum(1 / v if v else 0 for v in base.values()) / nb:.4f}")
(CONTEST / "runs" / "v2" / "run75_synth.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print("RUN75 SYNTH DONE")
