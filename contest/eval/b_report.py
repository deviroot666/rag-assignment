"""run39 B 보고용 재채점(호출 없음). 순위: run35(N=100 KURE) / 특약 혼동 보정(δ, λ) / run37(Sonnet 저장 결과). 본문: 원문 또는 앞쪽 채움.
지표 순서: MRR@5 / Hit@5 / Hit@1. 추가로 앞쪽 채움으로 정답 순위가 오른 질문의 '추가된 앞부분' 분류 재료를 runs/run39/front_gain.txt에 쓴다.
"""
import json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.clause_prior_exp import adjust
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok
from eval.fill import _load, _sides, fill
from eval.judge import coverage
from eval.rerank_embed_sweep import SETS

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
llm = json.loads((CONTEST / "runs/run37/llm_rank.json").read_text(encoding="utf-8"))
meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
ranges = load_clause_ranges()
sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}


def order_kure(it, rows, d=0.0, lam=0.0):
    r = adjust(it["question"], rows, d, lam) if (d or lam) else rows
    return rerank_filtered(it["question"], r, len(r), k=len(r), detector=detect_fuzzy)


def order_sonnet(it, rows):
    top = rerank_filtered(it["question"], rows, len(rows), k=len(rows), detector=detect_fuzzy)
    rk = [x - 1 for x in dict.fromkeys(llm[f"claude-sonnet-5-5|k20|v0|{it['question']}"]["ranking"]) if 1 <= x <= 20][:5]
    return [top[j] for j in rk] + [p for j, p in enumerate(top) if j not in rk]


def score(label, order_fn, mode):
    line, tot, flips = [label], [0.0, 0], 0
    for name, items in sets.items():
        ret, ranks = [], []
        for it, rows in zip(items, data[name]):
            od = order_fn(it, rows)
            new5 = [fill(it["question"], p, mode) for p in od[:5]]
            ok0 = [passage_ok(it, p, ranges) for p in od]
            ok1 = [passage_ok(it, p, ranges) for p in new5]
            if name in DEV:
                flips += sum(a and not b for a, b in zip(ok0[:5], ok1))
            r = next((i + 1 for i, x in enumerate(ok1) if x), None) or next((i + 1 for i, x in enumerate(ok0) if x and i >= 5), None)
            ranks.append(r)
            ret.append(new5)
        m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
        line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
        if name in DEV:
            tot[0] += m["MRR@5"] * len(items); tot[1] += len(items)
        if name == "synth":
            c = Counter("6+" if (r is None or r > 5) else r for r in ranks if r != 1)
            dist = [c[2], c[3], c[4], c[5], c["6+"]]
    print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {dist} | 정답→오답 {flips}", flush=True)


print("지표: MRR@5/Hit@5/Hit@1")
score("KURE N=100 원문", order_kure, "none")
score("KURE N=100 앞쪽채움 (보정 없음)", order_kure, "front")
for d, lam in ((1.0, 2.0), (0.75, 2.0)):
    score(f"KURE N=100 원문 + 보정 δ={d} λ={lam}", lambda it, rows: order_kure(it, rows, d, lam), "none")
    score(f"KURE N=100 앞쪽채움 + 보정 δ={d} λ={lam}", lambda it, rows: order_kure(it, rows, d, lam), "front")
score("run37(Sonnet) 원문", order_sonnet, "none")
score("run37(Sonnet) 앞쪽채움", order_sonnet, "front")

# 1c: 앞쪽 채움으로 첫 정답 순위가 오른 질문(KURE 순위, 보정 없음)
chunks, pos = _load()
out = []
for name, items in sets.items():
    for it, rows in zip(items, data[name]):
        od = order_kure(it, rows)[:5]
        new5 = [fill(it["question"], p, "front") for p in od]
        r0 = next((i + 1 for i, p in enumerate(od) if passage_ok(it, p, ranges)), None)
        r1 = next((i + 1 for i, p in enumerate(new5) if passage_ok(it, p, ranges)), None)
        if r1 is not None and (r0 is None or r1 < r0):
            p = od[r1 - 1]
            i = pos[(p["text"][:500], p["page"])]
            prev, cur, _ = _sides(i)
            head = prev[len(prev) - (500 - len(cur)):] if len(cur) < 500 else ""
            mp, mc = meta[i - 1], meta[i]
            same_jo = (mp["section"], mp["jo"]) == (mc["section"], mc["jo"])
            has_title = bool(re.search(r"(^|\n)\s*(#+\s*)?(-\s*)?제\s*\d+조(의\s*\d+)?\s", head))
            out.append(dict(set=name, qid=it["qid"], r0=r0, r1=r1, same_jo=same_jo, has_title=has_title, prev_jo=mp["jo"], cur_jo=mc["jo"],
                            cov_before=round(coverage(it["gold_text"], cur), 2), cov_after=round(coverage(it["gold_text"], head + cur), 2),
                            cov_head=round(coverage(it["gold_text"], head), 2), head=head, gold=it["gold_text"], cur=cur[:120]))
with open(CONTEST / "runs/run39/front_gain.txt", "w", encoding="utf-8") as f:
    for x in out:
        f.write(f"\n[{x['set']} {x['qid']} 순위 {x['r0']}→{x['r1']} 같은조={x['same_jo']} 제목포함={x['has_title']} 앞청크 조={x['prev_jo']} / 현재 조={x['cur_jo']} 포함률 {x['cov_before']}→{x['cov_after']} (앞부분만 {x['cov_head']})]\n GOLD: {x['gold'][:200]}\n HEAD: {x['head']!r}\n CUR : {x['cur']!r}\n")
print("앞쪽 채움으로 순위가 오른 질문:", len(out), Counter(x["set"] for x in out))
