"""LLM이 호출하는 도구의 실제 실행부. LLM은 검색하지 않고, 언제·무엇을 검색할지만 정한다."""
import json
import os
from pathlib import Path

import retriever

CONTRACTS = json.loads((Path(__file__).resolve().parent / "data" / "contracts.json").read_text(encoding="utf-8"))
MAX_K = 8
PAGE_CHAR_LIMIT = 3000
# CX1: 고객 계약이 있으면 가입하지 않은 특약 구간의 청크를 검색 후보에서 뺀다. 기본은 켬(채택), 끄려면 FILTER_UNHELD_RIDERS=0.
FILTER_UNHELD_RIDERS = os.getenv("FILTER_UNHELD_RIDERS", "1") != "0"
GENERAL_SECTIONS = {"안내·요약(소비자 안내문)", "주계약 약관", "별첨(법 조문·분류표)"}


def unheld_sections(customer_id):
    """고객이 가입하지 않은 특약 구간 이름 집합. 고객 계약이 없으면 빈 집합(제외하지 않음)."""
    c = CONTRACTS.get(customer_id)
    if not c:
        return set()
    return set(retriever.SECTION_NAMES) - GENERAL_SECTIONS - set(c["riders"])


def run_tool(name, args, customer_id, evidence):
    """도구 실행 -> LLM에 돌려줄 tool_result 문자열. 검색된 조각은 evidence(dict, id 키)에 모은다."""
    if name == "search_policy":
        k = max(1, min(int(args.get("k") or 5), MAX_K))
        exclude = unheld_sections(customer_id) if FILTER_UNHELD_RIDERS else None
        hits = retriever.search(args["query"], k=k, section=args.get("section") or None, exclude_sections=exclude)
        for h in hits:
            evidence.setdefault(h["id"], h)
        return json.dumps([{"id": h["id"], "page": h["page"], "section": h["section"], "clause": h["clause"],
                            "score": h["score"], "text": h["text"][:700]} for h in hits], ensure_ascii=False)
    if name == "get_clause":
        rows = retriever.get_page(int(args["page"]))
        for r in rows:
            evidence.setdefault(r["id"], {**r, "score": None})
        text = "\n".join(f"[{r['id']}] {r['text']}" for r in rows)[:PAGE_CHAR_LIMIT]
        return text or "해당 쪽이 없습니다."
    if name == "get_contract":
        c = CONTRACTS.get(customer_id)
        return json.dumps(c, ensure_ascii=False) if c else "선택된 고객 계약이 없습니다."
    return "알 수 없는 도구입니다."
