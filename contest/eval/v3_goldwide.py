"""가설 B: synth 정답 문장을 원문 위치에서 넓힌 판(v2, v3, v2b)을 만들고, 리더보드 결과를 아는 변경들을 판별로 다시 채점한다. 새 모델 채점 없음(저장된 점수만), 새 질문 생성 없음.
 v2 = 정답 문장 + 뒤 문장 1개 / v3 = 앞 문장 1개 + 정답 + 뒤 문장 1개 / v2b = 앞 문장 1개 + 정답
 문장 경계는 청크가 아니라 이어 붙인 본문(정리한 원문 전체)에서 잡는다(마침표·물음표·느낌표 뒤 공백, 한 문장 최대 200자).
사용: python -m eval.v3_goldwide   → 표 출력, eval/synth_gold_wide.json 저장"""
import json
import re
import sys
import unicodedata
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import v3_pathfix as PF
from eval.evaluate import load_clause_ranges, passage_ok
from eval.fill import clean_ext, clean_text, fill
from eval.select5 import select5
from eval.v3_judge import build as build73
from eval.v3_len import fill_max
from eval.v3_r75 import fill_piece, t_np
from eval.v3_space import fill_nospace
from eval.windows import _doc

ST = _doc()
DC = clean_text(clean_ext(ST["doc"]))
keep = [i for i, ch in enumerate(unicodedata.normalize("NFKC", DC)) if False]  # (자리 표시)
# 정규화 글자 → DC 위치 대응(NFKC가 글자 수를 바꿀 수 있어 글자 단위로 만든다)
N, MAP = [], []
for i, ch in enumerate(DC):
    for x in unicodedata.normalize("NFKC", ch):
        if unicodedata.category(x)[0] not in ("Z", "P", "C"):
            N.append(x)
            MAP.append(i)
N = "".join(N)
END = re.compile(r"(?<=[.!?])\s")
RATIO = len(N) / len(ST["doc"])


def widen(it, ci):
    from eval.judge import normalize
    g = normalize(it["gold_text"])
    guess = ST["spans"][ci][0] * RATIO
    best, p = None, N.find(g)
    while p != -1:
        if best is None or abs(p - guess) < abs(best - guess):
            best = p
        p = N.find(g, p + 1)
    if best is None:
        return None
    s, e = MAP[best], MAP[best + len(g) - 1] + 1
    nxt = END.search(DC, e + 1)
    ne = min(nxt.start() if nxt else e + 200, e + 200)
    prevs = [m.end() for m in END.finditer(DC, max(0, s - 200), max(0, s - 1))]
    ps = prevs[-1] if prevs else max(0, s - 200)
    if prevs and s - prevs[-1] < 5 and len(prevs) > 1:  # 정답이 문장 처음부터 시작하면 그 앞 문장
        ps = prevs[-2]
    return {"v2": DC[s:ne].strip(), "v3": DC[ps:ne].strip(), "v2b": DC[ps:e].strip()}


items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
wide, miss = {}, 0
for it in items:
    w = widen(it, cid[it["source_chunk"]])
    if w is None:
        miss += 1
        w = {k: it["gold_text"] for k in ("v2", "v3", "v2b")}
    wide[it["qid"]] = {"v1": it["gold_text"], **w}
(HERE / "synth_gold_wide.json").write_text(json.dumps(wide, ensure_ascii=False, indent=1), encoding="utf-8")
VERS = ["v1", "v2", "v3", "v2b"]
import statistics
print(f"넓힌 정답: 원문에서 위치를 못 찾아 그대로 둔 문항 {miss}/242")
for v in VERS:
    L = [len(wide[q][v]) for q in wide]
    print(f"  {v}: 평균 {statistics.mean(L):.0f}자 / 중앙 {statistics.median(L):.0f} / 최대 {max(L)} | 500자 초과 {sum(x > 500 for x in L)}, 350자 초과 {sum(x > 350 for x in L)}")

ranges = load_clause_ranges()
# 설정별 5칸(본문 포함)
CFG = {}
CFG["run56"] = {}
for key, q, it, rows in B.load_questions("synth", "run54"):
    top = B.by_score(q, rows, [p["score"] for p in rows], k=B.K)
    e1 = min(rows, key=lambda p: p["emb"])
    CFG["run56"][key] = (it, select5(q, top, "emb1", emb_top={"text": e1["text"], "page": e1["page"]}))
CFG["run73"] = {key: (it, t5) for key, _, it, t5, _ in build73("synth")}
CFG["run75"] = {key: (it, t5) for key, _, it, t5 in B.run_config("synth", {"scores": "run68", "arr": "c"})}
base = PF.build("synth", False)  # run99 순위, 본문 max
CFG["run99"] = {r["key"]: (r["it"], r["b5"]) for r in base}
body = lambda f: {r["key"]: (r["it"], [({"text": f(c, b), "page": b["page"]} if c is not None else b) for b, c in zip(r["b5"], r["src"])]) for r in base}  # noqa: E731
CFG["run103"] = body(lambda c, b: fill_nospace({"ci": c}))
CFG["run106"] = body(lambda c, b: fill_piece({"ci": c}, t_np))
chunk = lambda c: {"text": B.CHUNKS[c]["text"][:500], "page": B.CHUNKS[c]["page"]}  # noqa: E731
CFG["full(run53 본문)"] = body(lambda c, b: fill("", chunk(c), "both", None, "ext")["text"])
CFG["run63 본문(줄어든 만큼만 채움)"] = body(lambda c, b: fill("", chunk(c), "both", None, "ext", target=len(B.CHUNKS[c]["text"][:500]))["text"])
CFG["run64 본문(채움 없음)"] = body(lambda c, b: fill("", chunk(c), "none", None, "ext")["text"])
PF.USE.difference_update({ci for ci in PF.CH if PF.KIND[ci] == "목차"})
CFG["run119"] = {r["key"]: (r["it"], r["b5"]) for r in PF.build("synth", True)}


def ranks(cfg, v):
    return {k: next((i + 1 for i, p in enumerate(t5) if passage_ok({**it, "gold_text": wide[k][v]}, p, ranges)), None) for k, (it, t5) in CFG[cfg].items()}


R = {(c, v): ranks(c, v) for c in CFG for v in VERS}
(HERE / "synth_gold_wide_ranks.json").write_text(json.dumps({f"{c}|{v}": r for (c, v), r in R.items()}, ensure_ascii=False), encoding="utf-8")
n = 242
h1 = lambda d: sum(x == 1 for x in d.values())  # noqa: E731
mrr = lambda d: sum(1 / x if x else 0 for x in d.values()) / n  # noqa: E731
print("\n설정별 Hit@1 문항 수(MRR@5): " + " | ".join(v for v in VERS))
for c in CFG:
    print(f"  {c}: " + " | ".join(f"{h1(R[(c, v)])} ({mrr(R[(c, v)]):.4f})" for v in VERS))
CMP = [("1) run56 → run73 (배치 c)", "run56", "run73", "Hit@1 +4문항", +1), ("2) run73 → run75 (전체 청크 재순위)", "run73", "run75", "Hit@1 +3문항", +1), ("3) run99 → run119 (위계 위치 수정)", "run99", "run119", "Hit@1 -4문항", -1),
       ("4a) run99 → run103 (공백 제거)", "run99", "run103", "Hit@1 +4문항", +1), ("4b) run103 → run106 (문장부호 제거)", "run103", "run106", "Hit@1 +1문항", +1),
       ("5a) 본문 500자 → run63 본문", "full(run53 본문)", "run63 본문(줄어든 만큼만 채움)", "MRR -0.0171", -1), ("5b) 본문 500자 → run64 본문", "full(run53 본문)", "run64 본문(채움 없음)", "MRR -0.0211", -1)]
print("\n변경별 (고침 / 깸 / 순증, MRR@5 변화) — 방향이 리더보드와 맞으면 ○")
score = {v: 0 for v in VERS}
core = {v: 0 for v in VERS}
for name, a, b, lb, sign in CMP:
    line = f"  {name} [리더보드 {lb}]"
    for v in VERS:
        ra, rb = R[(a, v)], R[(b, v)]
        fix = sum(rb[k] == 1 and ra[k] != 1 for k in ra)
        brk = sum(ra[k] == 1 and rb[k] != 1 for k in ra)
        dm = mrr(rb) - mrr(ra)
        val = (fix - brk) if "Hit@1" in lb else dm
        ok = (val > 0) if sign > 0 else (val < 0)
        score[v] += ok
        core[v] += ok and name[0] in "123"
        line += f"\n      {v}: {fix} / {brk} / {fix - brk:+d}, MRR {dm:+.4f} {'○' if ok else '×'}"
    print(line)
print("\n판별 방향 일치 수(7개 중) / 1)~3) 일치 수: " + ", ".join(f"{v} {score[v]}/7 · {core[v]}/3" for v in VERS))
