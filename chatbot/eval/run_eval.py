"""멀티턴 정성 평가: python eval/run_eval.py --note "변경 내용" [--only S1,S3] [--no-save]

시나리오(scenarios.json)를 실제 파이프라인(pipeline.run_turn)으로 돌리고
- 규칙 채점: 상태(answer_status), 인용 쪽, 핵심 사실 포함, 재작성 품질, 인용문 원문 일치
- 루브릭 채점(Haiku 5.5): 근거 충실도 0~2, 완결성 0~2
결과는 eval/results/history.csv(실행당 1행), detail.csv(턴별), history.xlsx에 누적한다.
"""
import argparse
import csv
import datetime
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import llm  # noqa: E402
import pricing  # noqa: E402
import pipeline  # noqa: E402
import prompts  # noqa: E402
import retriever  # noqa: E402
import tools  # noqa: E402

RESULTS = HERE / "results"

RUBRIC_SYSTEM = """당신은 보험 약관 챗봇 답변을 채점하는 심사관이다. 근거 조각과 답변만 보고 판단한다.

# 근거 충실도 (faithfulness)
- 2: 답변의 모든 사실(금액·횟수·기간·조건)이 제공된 근거 조각에 그대로 있다.
- 1: 대부분 근거에 있으나 일부 표현이 부정확하거나, 근거에 없는 사소한 내용이 섞였다.
- 0: 근거에 없는 사실을 단정하거나 근거와 다르게 말한다.

고객 계약 정보(가입일·가입 특약·오늘 날짜)는 사실로 인정한다. 근거 조각의 약관 조건을 이 계약 정보에 적용한 계산은 감점하지 않는다.

# 완결성 (completeness)
- 2: 질문에 직접 답했고, 확정에 필요한 조건·예외를 빠뜨리지 않았다.
- 1: 답은 했으나 중요한 조건이나 예외가 빠졌거나 장황해서 핵심이 묻힌다.
- 0: 질문에 답하지 못했다.
issues에는 감점 이유를 한 문장으로 쓴다(만점이면 빈 문자열)."""
RUBRIC_SCHEMA = {"type": "object", "properties": {
    "faithfulness": {"type": "integer", "enum": [0, 1, 2]}, "completeness": {"type": "integer", "enum": [0, 1, 2]},
    "issues": {"type": "string"}}, "required": ["faithfulness", "completeness", "issues"], "additionalProperties": False}


def norm(s):
    return re.sub(r"\s+|\||<br>|[*#]", "", s)


def any_of(spec, text):
    return any(norm(opt) in norm(text) for opt in spec.split("|"))


GENERAL_SECTIONS = {"안내·요약(소비자 안내문)", "주계약 약관", "별첨(법 조문·분류표)"}


def unheld_cite(citations, contract):
    """미가입 특약 인용 지표: 인용 쪽 중 고객이 가입하지 않은 특약 구간 쪽이 하나라도 있으면 1, 없으면 0. 고객 계약이 없으면 N/A(빈 값)."""
    if not contract:
        return ""
    held = set(contract["riders"])
    return int(any(retriever.section_of(c["page"]) not in GENERAL_SECTIONS | held for c in citations))


def rubric(q, answer, cites, trace, contract):
    ev = "\n\n".join(f"[p.{c['page']}] {c['text'].strip()}" for c in cites)
    user = f"# 고객 계약 정보\n{prompts.fmt_contract(contract)}\n\n# 질문\n{q}\n\n# 근거 조각\n{ev}\n\n# 답변\n{answer}\n\n# Output format\nfaithfulness, completeness, issues."
    return llm.call_json("루브릭 채점", RUBRIC_SYSTEM, user, RUBRIC_SCHEMA, trace, max_tokens=700)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default=None, help="이번 실행에서 바꾼 내용 (필수)")
    ap.add_argument("--only", default="", help="시나리오 id 쉼표 구분")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--prompt-ver", default="v5", help="프롬프트 버전 이름(기록용)")
    ap.add_argument("--stream", action="store_true", help="스트리밍 경로로 실행해 첫 글자 시간을 잰다")
    ap.add_argument("--file", default="scenarios.json", help="시나리오 파일 (홀드아웃: scenarios_holdout.json)")
    a = ap.parse_args()
    if a.note is None:
        sys.exit("--note가 필요합니다 (변경 내용을 적어 주세요).")

    data = json.loads((HERE / a.file).read_text(encoding="utf-8"))["scenarios"]
    only = {x for x in a.only.split(",") if x}
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    retriever.warmup()
    rows = []
    for sc in data:
        if only and sc["id"] not in only:
            continue
        session = {"state": pipeline.new_session_state(), "memory": []}
        for n, t in enumerate(sc["turns"], 1):
            r = pipeline.run_turn(session, t["q"], sc["customer"], on_token=(lambda x: None) if a.stream else None)
            shown = r["answer"] or r["follow_up"]
            cited_pages = sorted({c["page"] for c in r["citations"]})
            answered = r["status"] in ("answered", "partial")
            status_ok = r["status"] in t["status"]
            page_ok = (not t["pages"]) or (not answered) or bool(set(cited_pages) & set(t["pages"]))
            fact_ok = all(any_of(m, shown) for m in t["must_include"]) if t["must_include"] and answered else True
            rewrite_ok = all(any_of(m, r["standalone"]) for m in t["rewrite"])
            ver = [c["verified"] for c in r["citations"]]
            tr = []
            rb = rubric(t["q"], r["answer"], r["citations"], tr, tools.CONTRACTS.get(sc["customer"])) if answered and r["citations"] else None
            llm_cost_calls = len(r["trace"]) + len(tr)
            cost = sum(pricing.call_cost_usd(llm.MODEL, x) for x in r["trace"])
            overhead = sum(pricing.call_cost_usd(llm.MODEL, x) for x in tr)
            row = {"run_id": run_id, "scenario": sc["id"], "turn": n, "question": t["q"], "standalone": r["standalone"],
                   "intent": r["intent"], "status": r["status"], "expected_status": "/".join(t["status"]),
                   "status_ok": int(status_ok), "page_ok": int(page_ok), "fact_ok": int(fact_ok), "rewrite_ok": int(rewrite_ok),
                   "cited_pages": ",".join(map(str, cited_pages)), "expected_pages": ",".join(map(str, t["pages"])),
                   "quote_verified": (sum(ver) / len(ver)) if ver else "", "faithfulness": rb["faithfulness"] if rb else "",
                   "completeness": rb["completeness"] if rb else "", "judge_issues": rb["issues"] if rb else "",
                   "rider_unheld_cite": unheld_cite(r["citations"], tools.CONTRACTS.get(sc["customer"])), "judge_score": r["judge"]["score"] if r["judge"] else "", "latency_s": r["latency"], "first_token_s": r.get("first_token_s") or "",
                   "calls": llm_cost_calls, "cost_usd": round(cost, 6), "eval_overhead_cost_usd": round(overhead, 6), "answer": shown}
            rows.append(row)
            RESULTS.mkdir(exist_ok=True)  # 진단용: 턴마다 실제 검색 질의(도구 호출·04b)와 판정을 따로 남긴다(detail.csv 열은 그대로)
            with open(RESULTS / "search_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": run_id, "prompt_ver": a.prompt_ver, "set": a.file, "scenario": sc["id"], "turn": n,
                                    "question": t["q"], "standalone": r["standalone"], "tool_calls": r["tool_calls"],
                                    "judge_first": r.get("judge_first"), "requery": r.get("requery"),
                                    "judge_final": {"score": r["judge"]["score"], "reason": r["judge"]["reason"]} if r["judge"] else None,
                                    "evidence_ids": [e["id"] for e in r["evidence"]],
                                    "citations": [{"id": c["id"], "page": c["page"], "verified": c["verified"]} for c in r["citations"]],
                                    "rider_before": r["state_before"].get("rider", ""), "rider_update": (r.get("state_update") or {}).get("rider"),
                                    "rider_after": r["state"].get("rider", ""),
                                    "status": r["status"]}, ensure_ascii=False) + "\n")
            flag = "OK " if status_ok and page_ok and fact_ok and rewrite_ok else "BAD"
            print(f"[{flag}] {sc['id']}-{n} {r['status']:9s} p={cited_pages} rw={int(rewrite_ok)} fact={int(fact_ok)} "
                  f"faith={row['faithfulness']} comp={row['completeness']} {r['latency']}s | {t['q']}", flush=True)

    def rate(k):
        return round(sum(x[k] for x in rows) / len(rows), 3)

    uc = [x["rider_unheld_cite"] for x in rows if x["rider_unheld_cite"] != ""]
    allok = [int(x["status_ok"] and x["page_ok"] and x["fact_ok"] and x["rewrite_ok"]) for x in rows]
    fa = [x["faithfulness"] for x in rows if x["faithfulness"] != ""]
    co = [x["completeness"] for x in rows if x["completeness"] != ""]
    qv = [x["quote_verified"] for x in rows if x["quote_verified"] != ""]
    lat = sorted(x["latency_s"] for x in rows)
    ft = [x["first_token_s"] for x in rows if x["first_token_s"] != ""]
    total_cost = sum(x["cost_usd"] for x in rows)
    summary = {"run_id": run_id, "model": llm.MODEL, "prompt_ver": a.prompt_ver, "set": ("holdout2" if "holdout2" in a.file else "holdout" if "holdout" in a.file else "dev") + ("+stream" if a.stream else ""), "note": a.note, "turns": len(rows), "all_pass": round(sum(allok) / len(rows), 3),
               "status_ok": rate("status_ok"), "page_ok": rate("page_ok"), "fact_ok": rate("fact_ok"),
               "rewrite_ok": rate("rewrite_ok"), "rider_unheld_cite": round(sum(uc) / len(uc), 3) if uc else "", "faithfulness_avg": round(sum(fa) / len(fa), 2) if fa else "",
               "completeness_avg": round(sum(co) / len(co), 2) if co else "", "quote_verified_avg": round(sum(qv) / len(qv), 3) if qv else "",
               "first_token_avg_s": round(sum(ft) / len(ft), 1) if ft else "", "latency_avg_s": round(sum(lat) / len(lat), 1), "latency_p95_s": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
               "total_cost_usd": round(total_cost, 4), "cost_per_turn_usd": round(total_cost / len(rows), 5),
               "cost_per_pass_usd": round(total_cost / max(1, sum(allok)), 5),
               "eval_overhead_cost_usd": round(sum(x["eval_overhead_cost_usd"] for x in rows), 4)}
    print("\n== 요약 ==")
    for k, v in summary.items():
        print(f"{k}: {v}")
    if a.no_save:
        return
    RESULTS.mkdir(exist_ok=True)
    for name, items in (("history.csv", [summary]), ("detail.csv", rows)):
        append_rows(RESULTS / name, items)
    export_xlsx()
    print("저장: eval/results/history.csv, detail.csv, history.xlsx")


def append_rows(path, items):
    """CSV에 행을 추가한다. 새 컬럼이 생기면 기존 행은 빈 값으로 채워 헤더를 합쳐 다시 쓴다(컬럼이 어긋나지 않게)."""
    old = []
    fields = []
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            fields = list(rd.fieldnames or [])
            old = list(rd)
    for it in items:
        for k in it:
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(old + items)


def export_xlsx():
    from openpyxl import Workbook
    wb = Workbook()
    for title, name in (("개선 히스토리", "history.csv"), ("턴별 상세", "detail.csv")):
        ws = wb.active if title == "개선 히스토리" else wb.create_sheet()
        ws.title = title
        with open(RESULTS / name, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                ws.append(row)
        ws.freeze_panes = "A2"
    wb.save(RESULTS / "history.xlsx")


if __name__ == "__main__":
    main()
