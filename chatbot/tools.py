"""LLM이 호출하는 도구의 실제 실행부. LLM은 검색하지 않고, 언제·무엇을 검색할지만 정한다."""
import json
from pathlib import Path

import retriever

CONTRACTS = json.loads((Path(__file__).resolve().parent / "data" / "contracts.json").read_text(encoding="utf-8"))
MAX_K = 8
PAGE_CHAR_LIMIT = 3000


def run_tool(name, args, customer_id, evidence):
    """도구 실행 -> LLM에 돌려줄 tool_result 문자열. 검색된 조각은 evidence(dict, id 키)에 모은다."""
    if name == "search_policy":
        k = max(1, min(int(args.get("k") or 5), MAX_K))
        hits = retriever.search(args["query"], k=k, section=args.get("section") or None)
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
