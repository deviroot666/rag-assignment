"""synth 보정: synth 242문항을 정답 출처별로 나누고, 리더보드 결과를 아는 변경 세 가지를 출처별 부분집합으로 다시 채점한다(GPU 불필요, 저장된 점수만).
사용: python -m eval.v3_calib"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval.evaluate import load_clause_ranges, passage_ok
from eval.select5 import select5
from eval import v3_pathfix as PF
from eval.v3_judge import build as build73

META2 = json.loads((HERE / "chunks_meta_v2.json").read_text(encoding="utf-8"))
ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731


def source_kind(ci):
    m = META2[ci]
    if m["kind"] == "front":
        return "앞부분(1~31쪽)"
    if m["why"] == "목차" or (m["kind"] == "special" and re.search(r"약.?관.?목.?차", B.CHUNKS[ci]["text"][:40])):
        return "목차"
    if m["why"] == "경계":
        return "부표·별첨 표"
    if m["kind"] == "appendix":
        return "별첨1 법 조문"
    return "본문 조항" if m["jo"] else "본문(조 제목 없음: 특약 표지·관 제목 등)"


items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
kind = {it["qid"]: source_kind(cid[it["source_chunk"]]) for it in items}
cnt = Counter(kind.values())
print("1) synth 242문항의 정답 출처: " + ", ".join(f"{k} {v} ({v / len(items):.0%})" for k, v in cnt.most_common()))
# 대회 질문 쪽 참고: run99 1위 청크의 출처 분포
C = PF.build("contest", False)
cc = Counter(source_kind(r["src"][0]) for r in C if r["src"][0] is not None)
print("   (참고) 대회 250문항에서 run99 1위 청크의 출처: " + ", ".join(f"{k} {v} ({v / 250:.0%})" for k, v in cc.most_common()))

# run56(nano 단독, 후보 300) / run73 / run75 / run99 / run119
r56 = {}
for key, q, it, rows in B.load_questions("synth", "run54"):
    top = B.by_score(q, rows, [p["score"] for p in rows], k=B.K)
    e1 = min(rows, key=lambda p: p["emb"])
    r56[key] = rank(it, select5(q, top, "emb1", emb_top={"text": e1["text"], "page": e1["page"]}))
r73 = {key: rank(it, t5) for key, _, it, t5, _ in build73("synth")}
r75 = {key: rank(it, t5) for key, _, it, t5 in B.run_config("synth", {"scores": "run68", "arr": "c"})}
r99 = {r["key"]: rank(r["it"], r["b5"]) for r in PF.build("synth", False)}
PF.USE.difference_update({ci for ci in PF.CH if PF.KIND[ci] == "목차"})
r119 = {r["key"]: rank(r["it"], r["b5"]) for r in PF.build("synth", True)}

subsets = {"전체": set(kind), "본문 조항만": {k for k, v in kind.items() if v == "본문 조항"},
           "본문 조항 + 별첨1 법 조문": {k for k, v in kind.items() if v in ("본문 조항", "별첨1 법 조문")},
           "부표·별첨 표만": {k for k, v in kind.items() if v == "부표·별첨 표"}, "앞부분·목차만": {k for k, v in kind.items() if v in ("앞부분(1~31쪽)", "목차")}}
print("2) 리더보드 결과를 아는 변경을 출처별 부분집합으로 다시 채점 (고침 / 깸 / 순증, Hit@1 변화)")
for name, a, b, lb in (("run56 → run73 (배치 c)", r56, r73, "+4문항"), ("run73 → run75 (전체 청크 재순위)", r73, r75, "+3문항"), ("run99 → run119 (위계 위치 수정)", r99, r119, "-4문항")):
    print(f"  {name} — 리더보드 Hit@1 {lb}")
    for sn, keys in subsets.items():
        n = len(keys)
        fix = sum(b[k] == 1 and a[k] != 1 for k in keys)
        brk = sum(a[k] == 1 and b[k] != 1 for k in keys)
        print(f"    {sn} ({n}문항): 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {sum(a[k] == 1 for k in keys) / n:.3f} → {sum(b[k] == 1 for k in keys) / n:.3f}"
              + (" | 바뀐 문항: " + ", ".join(f"{k}({kind[k][:2]}) {a[k]}→{b[k]}" for k in sorted(keys) if (a[k] == 1) != (b[k] == 1)) if sn == "전체" else ""))
(HERE / "synth_source_kind.json").write_text(json.dumps(kind, ensure_ascii=False), encoding="utf-8")
