"""run37 집계(호출 없음): 실패 31건 정답 순위 분포, 제출 passage 길이 분포, 이웃 채움(run06 extend) 오프라인 재채점."""
import json, sys, statistics
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok
from eval.neighbor import extend
from eval.rerank_embed_sweep import SETS

CAT = {"인접 청크": "sy027 sy075 sy099 sy192 sy204 sy205 sy243".split(),
       "동등한 답": "sy024 sy078 sy164 sy122 sy173 sy179 sy183 sy211 sy170 sy065 sy150".split(),
       "오판": ["sy094"],
       "(d) 라벨 의심": "sy007 sy084 sy095 sy133 sy237 sy045 sy090 sy110 sy154 sy004 sy123".split(),
       "(a') 입력 20 밖": ["sy038"]}
fails = {x["qid"]: x for x in json.loads((CONTEST / "runs/run37/synth_fail.json").read_text(encoding="utf-8"))}
assert sorted(q for v in CAT.values() for q in v) == sorted(fails), "분류 누락"
print("## 1. 정답 순위 분포 (2위/3위/4위/5위/5위 밖)")
def dist(qs):
    c = Counter(fails[q]["sonnet_rank_gold"] for q in qs)
    return [c[2], c[3], c[4], c[5], c[None]]
print("전체 31:", dist(fails))
for k, v in CAT.items():
    print(f"{k} {len(v)}:", dist(v))
print("(b) 19 합:", dist(CAT["인접 청크"] + CAT["동등한 답"] + CAT["오판"]))

print("\n## 2. passage 길이")
chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
def stat(name, ls):
    print(f"{name}: n={len(ls)} 평균 {statistics.mean(ls):.0f}자 중앙값 {statistics.median(ls):.0f} 500자 미만 {sum(l < 500 for l in ls) / len(ls):.1%} 400자 미만 {sum(l < 400 for l in ls) / len(ls):.1%} 최소 {min(ls)}")
stat("청크 전체(chunks_baseline)", [len(c["text"]) for c in chunks])
for r in ("run10", "run31"):
    sub = json.loads((CONTEST / f"runs/{r}/submission.json").read_text(encoding="utf-8"))["results"]
    ls = [len(c if isinstance(c, str) else c["text"]) for x in sub for c in x["contexts"]]
    stat(f"{r} 제출 파일 contexts", ls)
    texts = {c["text"][:500] for c in chunks}
    same = sum((c if isinstance(c, str) else c["text"]) in texts for x in sub for c in x["contexts"])
    print(f"  원문 청크와 글자 그대로 같은 passage: {same}/{len(ls)} (이웃 채움이 적용됐다면 다름)")

print("\n## 3. 이웃 채움 재채점")
ranges = load_clause_ranges()
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
cache = json.loads((CONTEST / "runs/run37/llm_rank.json").read_text(encoding="utf-8"))
tot = {"원문": [0.0, 0], "채움": [0.0, 0]}
for name, f in SETS.items():
    items = json.loads((HERE / f).read_text(encoding="utf-8"))
    base, ext = [], []
    for it, rows in zip(items, data[name]):
        top = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
        r = cache[f"claude-sonnet-5-5|k20|v0|{it['question']}"]
        rk = [x - 1 for x in dict.fromkeys(r["ranking"]) if 1 <= x <= len(top)][:5]
        od = (rk + [j for j in range(len(top)) if j not in rk])[:5]
        base.append([top[j] for j in od])
        ext.append([{**top[j], "text": extend(top[j]["text"])} for j in od])
        if name == "synth" and it["qid"] in fails:
            b1 = passage_ok(it, base[-1][0], ranges)
            e1 = passage_ok(it, ext[-1][0], ranges)
            fails[it["qid"]]["ext_top1_ok"] = e1
            fails[it["qid"]]["len_before"] = len(base[-1][0]["text"])
            fails[it["qid"]]["len_after"] = len(ext[-1][0]["text"])
    mb, _ = evaluate(items, normalize_retrieved(base, {}), ranges)
    me, _ = evaluate(items, normalize_retrieved(ext, {}), ranges)
    print(f"{name}: 원문 {mb['MRR@5']:.4f}/{mb['Hit@1']:.3f}/{mb['Hit@5']:.3f} → 이웃 채움 {me['MRR@5']:.4f}/{me['Hit@1']:.3f}/{me['Hit@5']:.3f}")
    tot["원문"][0] += mb["MRR@5"] * len(items); tot["채움"][0] += me["MRR@5"] * len(items)
    tot["원문"][1] += len(items); tot["채움"][1] += len(items)
print("가중 평균:", {k: round(v[0] / v[1], 4) for k, v in tot.items()})
for k, v in CAT.items():
    print(f"{k}: 1등을 채웠을 때 정답 판정 {sum(fails[q]['ext_top1_ok'] for q in v)}/{len(v)}", [(q, fails[q]["len_before"], fails[q]["len_after"], fails[q]["ext_top1_ok"]) for q in v] if k == "인접 청크" else "")
