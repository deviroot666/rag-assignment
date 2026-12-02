"""자체 평가 스크립트 (대회 채점 방식과 동일한 정답 판정 사용).

정답 판정: eval/judge.py — NFKC 정규화 후 공백·문장부호 제거, 글자 2-gram, gold 2-gram 중 passage(앞 500자)에
포함된 비율(multiset)이 0.7 이상이면 정답. passage 하나 단위로 판정.
special_clause가 있는 질문은 해당 특약 쪽 범위(eval/clause_map.json)의 passage만 정답 처리.

사용법 (contest 폴더에서):
  python eval/evaluate.py                              # baseline 검색기로 바텀업·탑다운 모두 평가
  python eval/evaluate.py --results runs/run02/eval_results.json   # submission 형식 결과 평가
  python eval/evaluate.py --retriever mymod:search     # 검색 함수: search(질문 리스트, k=5) -> 질문별 passage 리스트
  python eval/evaluate.py --save runs/run01            # 결과를 runs/run01/self_eval.json 에 저장

submission 형식 결과: {"results": [{"id": "<qid>", "contexts": ["passage", ...]}]}  (passage는 문자열 또는 {"text","page"})
쪽 번호가 없는 문자열 passage는 baseline 청크 목록(eval/chunks_baseline.json)과 본문이 같으면 쪽을 찾아 붙인다.
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.judge import coverage, is_correct  # noqa: E402

K = 5


def load_clause_ranges():
    secs = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
    return {s["name"]: (s["start"], s["end"]) for s in secs}


def load_text_to_page():
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    return {c["text"][:500]: c["page"] for c in chunks}


def passage_ok(item, passage, clause_ranges):
    """passage = {'text', 'page'(없으면 None)}. 정답 여부 반환."""
    if not is_correct(item["gold_text"], passage["text"]):
        return False
    clause = item.get("special_clause")
    if clause:
        page = passage.get("page")
        if page is None:
            return False
        lo, hi = clause_ranges[clause]
        return lo <= page <= hi
    return True


def evaluate(items, retrieved, clause_ranges):
    """items: 평가셋, retrieved: 질문별 passage 리스트(최대 5). 지표와 질문별 상세 반환."""
    details, rr_sum, h1, h5 = [], 0.0, 0, 0
    for item, passages in zip(items, retrieved):
        passages = passages[:K]
        rank = None
        for r, p in enumerate(passages, 1):
            if passage_ok(item, p, clause_ranges):
                rank = r
                break
        rr_sum += 1.0 / rank if rank else 0.0
        h1 += rank == 1
        h5 += rank is not None
        details.append({
            "qid": item["qid"], "question": item["question"], "gold_page": item["page"],
            "special_clause": item.get("special_clause"), "type": item.get("type") or item.get("section"),
            "rank": rank, "top5_pages": [p.get("page") for p in passages],
            "top5_coverage": [round(coverage(item["gold_text"], p["text"]), 2) for p in passages],
        })
    n = len(items)
    return {"n": n, "MRR@5": rr_sum / n, "Hit@1": h1 / n, "Hit@5": h5 / n}, details


def normalize_retrieved(raw, text_to_page):
    out = []
    for plist in raw:
        row = []
        for p in plist:
            if isinstance(p, str):
                p = {"text": p, "page": text_to_page.get(p[:500])}
            else:
                p = {"text": p["text"], "page": p.get("page")}
            row.append(p)
        out.append(row)
    return out


def print_report(name, metrics, details, unmapped):
    print(f"\n===== {name} (n={metrics['n']}) =====")
    print(f"MRR@5 {metrics['MRR@5']:.4f} | Hit@1 {metrics['Hit@1']:.4f} | Hit@5 {metrics['Hit@5']:.4f}")
    if unmapped:
        print(f"(쪽 번호를 못 찾은 passage {unmapped}개: 특약 지정 질문에서는 오답 처리)")
    wrong = [d for d in details if d["rank"] is None]
    print(f"-- 틀린 질문(Top-5에 정답 없음) {len(wrong)}개 --")
    for d in wrong:
        sc = f" [특약:{d['special_clause']}]" if d["special_clause"] else ""
        print(f"{d['qid']}{sc} {d['question']}\n    정답 쪽: {d['gold_page']} | Top-5 쪽: {d['top5_pages']}")
    low = [d for d in details if d["rank"] not in (None, 1)]
    print(f"-- 정답이 1위가 아닌 질문 {len(low)}개 (순위): " + ", ".join(f"{d['qid']}:{d['rank']}위" for d in low))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", help="모듈:함수 (기본: eval.baseline_retriever:search_many)")
    ap.add_argument("--results", help="submission 형식 결과 json (id = 평가셋 qid)")
    ap.add_argument("--bottomup", default=str(HERE / "eval_set.json"))
    ap.add_argument("--topdown", default=str(HERE / "eval_set_topdown.json"))
    ap.add_argument("--save", help="결과를 저장할 폴더 (예: runs/run01)")
    ap.add_argument("--no-push", action="store_true", help="채점 사이트 자동 전송 끄기")
    args = ap.parse_args()

    clause_ranges = load_clause_ranges()
    text_to_page = load_text_to_page()
    sets = {"바텀업": json.loads(Path(args.bottomup).read_text(encoding="utf-8")),
            "탑다운": json.loads(Path(args.topdown).read_text(encoding="utf-8"))}

    if args.results:
        res = {r["id"]: r["contexts"] for r in json.loads(Path(args.results).read_text(encoding="utf-8"))["results"]}
        get = lambda items: [res[i["qid"]] for i in items]  # noqa: E731
    else:
        mod, fn = (args.retriever or "eval.baseline_retriever:search_many").split(":")
        search = getattr(importlib.import_module(mod), fn)
        get = lambda items: search([i["question"] for i in items], k=K)  # noqa: E731

    summary = {}
    for name, items in sets.items():
        retrieved = normalize_retrieved(get(items), text_to_page)
        unmapped = sum(1 for row in retrieved for p in row if p["page"] is None)
        metrics, details = evaluate(items, retrieved, clause_ranges)
        print_report(name, metrics, details, unmapped)
        summary[name] = {"metrics": metrics, "details": details,
                         "retrieved": [[{"page": p["page"], "text": p["text"]} for p in row] for row in retrieved]}
    print("\n===== 요약 =====")
    for name, s in summary.items():
        m = s["metrics"]
        print(f"{name}: MRR@5 {m['MRR@5']:.4f} | Hit@1 {m['Hit@1']:.4f} | Hit@5 {m['Hit@5']:.4f} (n={m['n']})")
    if not args.no_push:  # 채점 사이트(8765)에 자동 전송, 서버가 꺼져 있으면 건너뜀
        from grader.push import push
        name = Path(args.save).name if args.save else time.strftime("eval_%m%d_%H%M%S")
        rows = [(d["qid"], [p["text"] for p in r]) for s, items in sets.items()
                for d, r in zip(summary[s]["details"], summary[s]["retrieved"])]
        push(name, rows, desc=f"evaluate.py {args.retriever or args.results or ''}".strip())
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "self_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print("저장:", out / "self_eval.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
