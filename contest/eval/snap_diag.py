"""run36 인용구 진단: 인용구 포함률이 정답 후보를 가려내는지 본다(호출 없음)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.evaluate import load_clause_ranges, passage_ok
from eval.judge import coverage
from eval.rerank_embed_sweep import SETS
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
cache = json.loads((CONTEST / "runs/run36/llm_rank.json").read_text(encoding="utf-8"))
ranges = load_clause_ranges()
st = dict(n=0, top1_ok=0, h5=0, in20=0, q_all_ok=0, q_exact=0, q_none=0)
for name, f in SETS.items():
    for it, rows in zip(json.loads((HERE / f).read_text(encoding="utf-8")), data[name]):
        top = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
        ok = [passage_ok(it, p, ranges) for p in top]
        r = cache[f"claude-sonnet-5-5|k20|v0|{it['question']}"]
        rk = [x - 1 for x in dict.fromkeys(r["ranking"]) if 1 <= x <= len(top)][:5]
        st["n"] += 1
        st["in20"] += any(ok)
        st["top1_ok"] += bool(rk) and ok[rk[0]]
        st["h5"] += any(ok[j] for j in rk)
        q = r["quote"].strip()
        if not q:
            st["q_none"] += 1
            continue
        cov = [coverage(q, p["text"]) for p in top]
        mx = max(cov)
        st["q_exact"] += mx >= 0.95
        best = [j for j, c in enumerate(cov) if c == mx]
        st["q_all_ok"] += any(ok[j] for j in best)
print(st)
