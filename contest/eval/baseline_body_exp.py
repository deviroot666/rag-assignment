"""run63·64 Q2: 본문을 baseline 청크 기준으로 되돌리는 실험(CPU, 재순위 없음, API 없음).
전제 확인(eval/baseline_repro.py): baseline.py 설정으로 다시 만든 청크 772개가 우리 청크와 id·쪽·본문까지 모두 같다. 따라서 '가장 많이 겹치는 baseline 청크'는 자기 자신이다.
 run63: baseline 청크에 확장 기호 정리, 정리로 줄어든 만큼만(정리 전 청크 길이까지) 앞뒤 균등으로 채움, 70% 이상 겹치면 중복 교체
 run64: baseline 청크에 확장 기호 정리만(채움 없음), 중복 교체 70%
 기준 run53: 확장 정리 + 500자까지 앞뒤 균등 + 중복 교체 70%
순위는 run53과 같음(자체 셋: run35 캐시 상위 20개, 대회: run39 후보). synth는 기호 제거 정답. 지표 MRR@5/Hit@5/Hit@1.
"""
import json, statistics, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok
from eval.fill import clean_ext, fill
from eval.judge import coverage
from eval.make_run01 import check_format
from eval.rerank_embed_sweep import SETS

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]


def body(p, kind):
    if kind == "run53":
        return fill("", p, "both", None, "ext")
    if kind == "run63":
        return fill("", p, "both", None, "ext", target=len(p["text"][:500]))
    return {**p, "text": clean_ext(p["text"]).strip()[:500]}


def pick(cands, kind, dedup=0.7):
    kept, dropped, repl = [], [], 0
    for rank, p in enumerate(cands):
        f = body(p, kind)
        own = clean_ext(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept):
            dropped.append(f)
            repl += rank < 5
            continue
        kept.append(f)
        if len(kept) == 5:
            break
    return kept + dropped[:5 - len(kept)], repl


ranges = load_clause_ranges()
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
files = {**SETS, "synth": "eval_set_synth_clean.json"}
sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
ranks = {}
for kind, label in (("run53", "run53 (500자 채움)"), ("run63", "run63 (정리로 줄어든 만큼만 채움)"), ("run64", "run64 (정리만, 채움 없음)")):
    line, tot = [label], [0.0, 0]
    for name, items in sets.items():
        ret = []
        for it, rows in zip(items, data[name]):
            od = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
            top, _ = pick(od, kind)
            ret.append(top)
            ranks[(kind, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
        m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
        line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
        if name in DEV:
            tot[0] += m["MRR@5"] * len(items); tot[1] += len(items)
    c = Counter("6+" if ranks[(kind, "synth", it["qid"])] is None else ranks[(kind, "synth", it["qid"])] for it in sets["synth"])
    extra = ""
    if kind != "run53":
        dev = [(n, it["qid"]) for n in DEV for it in sets[n]]
        b = lambda x: ranks[("run53", *x)]
        r = lambda x: ranks[(kind, *x)]
        extra = f" | run53 대비(개발셋) 정답→오답 {sum(b(x) is not None and r(x) is None for x in dev)}, 순위 하락 {sum(b(x) is not None and (r(x) is None or r(x) > b(x)) for x in dev)}, 순위 상승 {sum(r(x) is not None and (b(x) is None or r(x) < b(x)) for x in dev)}"
    print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra, flush=True)
cands = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
base = None
for kind in ("run53", "run63", "run64"):
    out, lens, repl = [], [], 0
    for r in cands:
        top, n = pick(r["cands"], kind)
        repl += n
        out.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in top]})
        lens += [len(p["text"][:500]) for p in top]
    if kind == "run53":
        base = out
        print(f"run53 대회 파일: 평균 {statistics.mean(lens):.0f}자, 상위5 교체 {repl}")
        continue
    d = CONTEST / "runs" / kind
    d.mkdir(parents=True, exist_ok=True)
    path = d / "submission.json"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    same_chunks = sum(len(set(a["contexts"])) for a in out)
    print(f"{kind} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 평균 {statistics.mean(lens):.0f}자, 상위5 교체 {repl} | run53과 passage 구성이 다른 문항 {sum(a['contexts'] != b_['contexts'] for a, b_ in zip(out, base))}/250")
