"""특약 구분 정확도 측정.

질문이 가리키는 특약(정답 섹션)을 검색 결과가 제대로 잡았는지 본다. passage 내용이 맞는지가 아니라
"어느 특약 범위(clause_map.json)의 쪽에서 가져왔는가"만 평가한다.

정답 섹션: special_clause가 있으면 그 특약, 없으면 gold 쪽이 속한 섹션(보통 본문).
지표 (질문 단위 평균):
  Sec@1      1위 passage가 정답 섹션이다
  SecHit@5   Top-5 안에 정답 섹션 passage가 하나라도 있다
  SecPrec@5  Top-5 중 정답 섹션 passage 비율
  Foreign@5  Top-5 중 '다른 특약'에서 온 passage 비율 (특약 혼동의 직접 지표)
  Confused   1위가 다른 특약인 질문 수

사용법 (contest 폴더에서):
  python eval/clause_acc.py runs/run30/self_eval.json            # evaluate.py --save 결과
  python eval/clause_acc.py --results runs/run02/eval_results.json   # submission 형식 (id = 평가셋 qid)
  python eval/clause_acc.py runs/run30/self_eval.json runs/run21/self_eval.json   # 여러 run 비교
  옵션: --verbose 혼동 질문 상세, --only-special 특약 지정 질문만
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "탑다운2": "eval_set_topdown2.json"}


def load_sections():
    secs = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
    return [(s["name"], s["kind"], s["start"], s["end"]) for s in secs]


def section_of(page, secs):
    if page is None:
        return None
    page = int(page)
    for name, _kind, lo, hi in secs:
        if lo <= page <= hi:
            return name
    return None


def load_items():
    return {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()
            if (HERE / f).exists()}


def load_text_to_page():
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    return {c["text"][:500]: c["page"] for c in chunks}


def pages_from_self_eval(path):
    """self_eval.json -> {qid: [쪽 번호(최대 5)]}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for s in data.values():
        for d, row in zip(s["details"], s["retrieved"]):
            out[d["qid"]] = [p.get("page") for p in row]
    return out


def pages_from_results(path):
    t2p = load_text_to_page()
    out = {}
    for r in json.loads(Path(path).read_text(encoding="utf-8"))["results"]:
        out[r["id"]] = [(p.get("page") if isinstance(p, dict) else t2p.get(p[:500])) for p in r["contexts"]]
    return out


def analyze(pages_by_qid, items_by_set, secs, only_special=False):
    kinds = {n: k for n, k, _, _ in secs}
    rows = []
    for setname, items in items_by_set.items():
        for it in items:
            if it["qid"] not in pages_by_qid:
                continue
            if only_special and not it.get("special_clause"):
                continue
            gold = it.get("special_clause") or section_of(it.get("page"), secs)
            got = [section_of(p, secs) for p in pages_by_qid[it["qid"]][:5]]
            n = max(len(got), 1)
            foreign = [g for g in got if g and g != gold and kinds.get(g) == "special"]
            rows.append({
                "set": setname, "qid": it["qid"], "question": it["question"], "gold": gold,
                "has_clause": bool(it.get("special_clause")), "got": got,
                "sec1": bool(got) and got[0] == gold,
                "sechit5": gold in got,
                "secprec5": sum(g == gold for g in got) / n,
                "foreign5": len(foreign) / n,
                "confused": bool(got) and got[0] != gold and kinds.get(got[0]) == "special",
            })
    return rows


def agg(rows):
    n = len(rows)
    if not n:
        return None
    return {"n": n, "Sec@1": sum(r["sec1"] for r in rows) / n, "SecHit@5": sum(r["sechit5"] for r in rows) / n,
            "SecPrec@5": sum(r["secprec5"] for r in rows) / n, "Foreign@5": sum(r["foreign5"] for r in rows) / n,
            "Confused": sum(r["confused"] for r in rows)}


def fmt(m):
    return (f"n={m['n']:>3} | Sec@1 {m['Sec@1']:.3f} | SecHit@5 {m['SecHit@5']:.3f} | "
            f"SecPrec@5 {m['SecPrec@5']:.3f} | Foreign@5 {m['Foreign@5']:.3f} | 1위 혼동 {m['Confused']}")


def report(label, rows, verbose):
    print(f"\n===== {label} =====")
    groups = [("전체", rows), ("특약 지정 질문", [r for r in rows if r["has_clause"]]),
              ("특약 미지정 질문", [r for r in rows if not r["has_clause"]])]
    groups += [(f"[{s}]", [r for r in rows if r["set"] == s]) for s in dict.fromkeys(r["set"] for r in rows)]
    for name, g in groups:
        m = agg(g)
        if m:
            print(f"{name:<14} {fmt(m)}")
    conf = Counter((r["gold"], r["got"][0]) for r in rows if r["got"] and r["got"][0] != r["gold"])
    if conf:
        print("-- 1위 섹션 혼동 (정답 -> 1위): 횟수 --")
        for (g, w), c in conf.most_common(10):
            print(f"  {g} -> {w}: {c}")
    if verbose:
        print("-- 1위가 정답 섹션이 아닌 질문 --")
        for r in rows:
            if not r["sec1"]:
                print(f"{r['qid']} [{r['gold']}] {r['question']}\n    Top-5 섹션: {r['got']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("self_eval", nargs="*", help="evaluate.py --save 가 만든 self_eval.json (여러 개면 비교)")
    ap.add_argument("--results", action="append", default=[], help="submission 형식 결과 json")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only-special", action="store_true")
    args = ap.parse_args()
    if not args.self_eval and not args.results:
        ap.error("self_eval.json 또는 --results 필요")

    secs, items = load_sections(), load_items()
    summary = []
    for path in args.self_eval:
        rows = analyze(pages_from_self_eval(path), items, secs, args.only_special)
        report(path, rows, args.verbose)
        summary.append((path, agg(rows)))
    for path in args.results:
        rows = analyze(pages_from_results(path), items, secs, args.only_special)
        report(path, rows, args.verbose)
        summary.append((path, agg(rows)))
    if len(summary) > 1:
        print("\n===== 비교 =====")
        for p, m in summary:
            print(f"{p}: {fmt(m)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
