"""한 턴 8단계 파이프라인: 입력 → 재작성 → 의도 분류 → 검색(Function calling) → 근거 판정 → 답변+구조화 출력 → 검증 → 상태 갱신.

모든 호출은 Haiku 5.5. 단계별 지연·토큰은 trace에 남긴다.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import llm
import prompts as P
import tools

MAX_MEMORY_TURNS = 99 if P.CONTEXT_FULL else 3   # 최근 N턴만 모델에 보낸다 (원본 이력은 서버에만). CONTEXT=full 실험에서는 전체
MAX_TOOL_CALLS = 4     # 한 턴 도구 호출 상한
MAX_EVIDENCE = 8       # 판정·답변에 보내는 근거 조각 상한

REFUSE_OUT_OF_SCOPE = "이 약관(치아보험 판매약관)으로 답할 수 없는 질문입니다. 약관 밖 내용은 안내하지 않습니다."
WITHHOLD_NO_EVIDENCE = "약관에서 이 질문과 관련된 근거를 찾지 못해 답변을 보류합니다. 질문을 더 구체적으로(치료 종류, 특약 이름 등) 알려 주시면 다시 찾아보겠습니다."


def new_session_state():
    return {"product": "", "rider": "", "incident": "", "incident_date": "", "topic": ""}


def _norm(s):
    """표·마크다운 기호를 빼고 공백을 없애 인용문 일치를 본다."""
    return re.sub(r"\s+|\||<br>|[*#]", "", s)


def rewrite(question, state, memory, trace):
    out = llm.call_json("02 질의 재작성", P.REWRITE_SYSTEM, P.build_rewrite_user(question, state, memory),
                        P.REWRITE_SCHEMA, trace, max_tokens=600)
    return out["standalone_question"].strip() or question


def classify(standalone, trace):
    return llm.call_json("03 의도 분류", P.INTENT_SYSTEM, P.build_intent_user(standalone), P.INTENT_SCHEMA, trace, max_tokens=600)


def search_with_tools(standalone, state, customer_id, trace):
    contract = tools.CONTRACTS.get(customer_id)
    """LLM이 도구를 고르고 앱이 실행한다. 검색이 한 번도 안 나오면 기본 검색으로 보완한다."""
    evidence, calls = {}, []
    messages = [{"role": "user", "content": P.build_search_user(standalone, state, contract)}]
    for _ in range(MAX_TOOL_CALLS + 1):
        t = time.time()
        r = llm.client().messages.create(model=llm.MODEL, max_tokens=500, system=llm.system_blocks(P.SEARCH_SYSTEM),
                                         thinking={"type": "disabled"}, tools=P.TOOLS, messages=messages)
        trace.append({"stage": "04 약관 검색(도구 선택)", "sec": round(time.time() - t, 2), **llm.usage_dict(r.usage)})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses or len(calls) >= MAX_TOOL_CALLS:
            break
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for b in uses:
            if len(calls) >= MAX_TOOL_CALLS:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "도구 호출 상한에 도달했습니다."})
                continue
            t2 = time.time()
            res = tools.run_tool(b.name, b.input, customer_id, evidence)
            calls.append({"tool": b.name, "args": b.input, "sec": round(time.time() - t2, 2)})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": res})
        messages.append({"role": "user", "content": results})
    if not any(c["tool"] == "search_policy" for c in calls):
        tools.run_tool("search_policy", {"query": standalone, "k": 5}, customer_id, evidence)
        calls.append({"tool": "search_policy", "args": {"query": standalone, "k": 5}, "fallback": True})
    ranked = sorted(evidence.values(), key=lambda e: -(e.get("score") if e.get("score") is not None else -1))
    return ranked[:MAX_EVIDENCE], calls


def requery(question, standalone, reason, trace):
    out = llm.call_json("04b 재검색 질의 생성", P.REQUERY_SYSTEM, P.build_requery_user(question, standalone, reason),
                        P.REQUERY_SCHEMA, trace, max_tokens=300)
    return out["query"].strip()


def judge(standalone, evidence, trace):
    if not evidence:
        return {"score": 0, "reason": "검색 결과 없음", "missing_info": []}
    return llm.call_json("05 근거 판정", P.JUDGE_SYSTEM, P.build_judge_user(standalone, evidence), P.JUDGE_SCHEMA, trace, max_tokens=900)


def _quote_match(quote, text):
    """인용문이 원문에 있는지: 공백·표 기호를 뺀 완전 포함이거나, 글자 2-gram의 85% 이상이 원문에 있으면 일치로 본다."""
    q, t = _norm(quote), _norm(text)
    if not q:
        return False
    if q in t:
        return True
    grams = {q[i:i + 2] for i in range(len(q) - 1)}
    return bool(grams) and sum(g in t for g in grams) / len(grams) >= 0.85


def validate_citations(raw, evidence):
    """LLM이 적은 인용을 근거 목록과 대조해 쪽·조항은 코드가 채우고, 인용문이 원문에 있는지 확인한다."""
    by_id = {e["id"]: e for e in evidence}
    out = []
    for c in raw:
        e = by_id.get(c["chunk_id"])
        if not e:
            continue
        out.append({"id": e["id"], "page": e["page"], "clause": e["clause"], "quote": c["quote"],
                    "verified": _quote_match(c["quote"], e["text"]), "text": e["text"]})
    return out


def run_turn(session, question, customer_id, emit=None, on_token=None):
    """emit(text)가 있으면 단계가 끝날 때마다 진행 상황을, on_token(글자)가 있으면 답변이 생성되는 대로 글자를 알린다(웹 화면 표시용)."""
    emit = emit or (lambda text: None)
    t0 = time.time()
    trace, first = [], {}
    state, memory = session["state"], session["memory"][-MAX_MEMORY_TURNS:]
    state_before = dict(state)  # 진단용: 이 턴 시작 시 상태
    f_spec = spec_ev = None
    gate, lock = {"open": False, "drop": False, "buf": []}, threading.Lock()

    def tok(text):  # 스트리밍: JSON의 answer 값이 생기는 대로 글자를 내보낸다
        first.setdefault("t", round(time.time() - t0, 2))
        on_token(text)

    def gated(text):  # C: 판정이 통과할 때까지 글자를 모아 둔다
        with lock:
            if gate["drop"]:
                return
            if gate["open"]:
                tok(text)
            else:
                gate["buf"].append(text)

    def open_gate():
        with lock:
            gate["open"] = True
            for x in gate["buf"]:
                tok(x)
            gate["buf"] = []

    def drop_gate():
        with lock:
            gate["drop"], gate["buf"] = True, []

    def build_user(ev, jj):
        return P.build_answer_user(question, standalone, intent["intent"], state, memory, ev, jj, tools.CONTRACTS.get(customer_id))

    def answer_call(user_msg, on_tok):
        if on_tok:
            return llm.call_json_stream("06·07 답변+구조화 출력", P.ANSWER_SYSTEM, user_msg, P.ANSWER_SCHEMA, trace, on_tok, max_tokens=2500)
        return llm.call_json("06·07 답변+구조화 출력", P.ANSWER_SYSTEM, user_msg, P.ANSWER_SCHEMA, trace, max_tokens=2500)

    emit("질문을 검색용으로 다시 쓰는 중")
    standalone = rewrite(question, state, memory, trace)
    emit(f"재작성: {standalone}")
    with ThreadPoolExecutor(2) as ex:  # 의도 분류와 검색은 서로 의존하지 않아 병렬로 돌린다
        f_intent = ex.submit(classify, standalone, trace)
        f_search = ex.submit(search_with_tools, standalone, state, customer_id, trace)
        intent = f_intent.result()
        search_out = f_search.result()
    emit(f"의도: {intent['intent']} · 약관 검색 완료")
    result = {"question": question, "standalone": standalone, "intent": intent["intent"],
              "citations": [], "evidence": [], "follow_up": "", "judge": None, "tool_calls": []}

    if intent["intent"] == "약관외":
        result.update(status="refused", answer=REFUSE_OUT_OF_SCOPE)
    else:
        evidence, calls = search_out
        result["tool_calls"], result["evidence"] = calls, evidence
        f_spec = spec_ev = None
        if P.SPEC_ANSWER and evidence:  # C: 판정과 답변을 병렬로 돌린다(답변 프롬프트에는 판정 구역이 없다)
            spec_ev = evidence
            f_spec = ThreadPoolExecutor(1).submit(answer_call, build_user(evidence, None), gated if on_token else None)
        j = judge(standalone, evidence, trace)
        if f_spec is not None:
            open_gate() if j["score"] > 0 else drop_gate()
        result["judge_first"] = {"score": j["score"], "reason": j["reason"]}  # 진단용: 재검색 전 첫 판정
        if j["score"] == 0:
            # 근거 0점이면 질의를 바꿔 다시 검색한다: Haiku가 약관 용어로 다른 질의를 만들고, 원 질문 검색도 함께 한다
            emit("근거가 없어 질의를 바꿔 재검색")
            alt = requery(question, standalone, j["reason"], trace)
            result["requery"] = alt  # 진단용: 04b가 만든 새 질의(실행 안 했으면 이 키가 없다)
            more = {e["id"]: e for e in evidence}
            for q in dict.fromkeys([alt, question.strip()]):  # 중복 제거, 순서 유지
                if q and q != standalone:
                    tools.run_tool("search_policy", {"query": q, "k": 5}, customer_id, more)
                    calls.append({"tool": "search_policy", "args": {"query": q, "k": 5}, "retry": True})
            evidence = sorted(more.values(), key=lambda e: -(e.get("score") if e.get("score") is not None else -1))[:MAX_EVIDENCE]
            result["evidence"] = evidence
            j = judge(standalone, evidence, trace)
        result["judge"] = j
        emit(f"근거 판정: {j['score']}점")
        if j["score"] == 0:
            if j["missing_info"]:
                result.update(status="clarify", answer="", follow_up="확인이 필요합니다: " + ", ".join(j["missing_info"]))
            else:
                result.update(status="withheld", answer=WITHHOLD_NO_EVIDENCE)
        else:
            if f_spec is not None and evidence is spec_ev:  # C: 판정과 병렬로 만든 답변을 그대로 쓴다
                out = f_spec.result()
            else:
                out = answer_call(build_user(evidence, None if P.SPEC_ANSWER else j), tok if on_token else None)
            cites = validate_citations(out["citations"], evidence)
            status = out["answer_status"]
            if status in ("answered", "partial") and not cites:  # 인용 없는 답변은 내보내지 않는다
                status, out["answer"] = "withheld", WITHHOLD_NO_EVIDENCE
            result.update(status=status, answer=out["answer"], follow_up=out.get("follow_up_question", ""),
                          citations=cites, condition_checks=out["condition_checks"])
            result["state_update"] = dict(out.get("state_update") or {})  # 진단용: LLM이 낸 원래 state_update
            for k, v in result["state_update"].items():
                if v and k in state:
                    state[k] = v

    if f_spec is not None:  # 버려진 병렬 답변도 끝까지 기다려 trace(비용)에 남긴다
        try:
            f_spec.result()
        except Exception:
            pass
    shown = result["answer"] or result["follow_up"]
    session["memory"].append({"q": question, "a": shown})
    result.update(state_before=state_before, state=dict(state), trace=trace, latency=round(time.time() - t0, 2), first_token_s=first.get("t"))
    return result


def summarize(history, customer_id):
    """상담 이력을 요약한다. 쪽·조항 인용은 LLM이 쓰지 않고 해당 턴의 검증된 인용에서 코드가 붙인다."""
    if not history:
        return None
    trace = []
    out = llm.call_json("상담 이력 요약", P.SUMMARY_SYSTEM, P.build_summary_user(history, tools.CONTRACTS.get(customer_id)),
                        P.SUMMARY_SCHEMA, trace, max_tokens=1500)
    items = []
    for it in out["items"]:
        if not 1 <= it["turn"] <= len(history):
            continue
        cites = [{"page": c["page"], "clause": c["clause"]} for c in history[it["turn"] - 1]["citations"]]
        seen, uniq = set(), []
        for c in cites:
            if (c["page"], c["clause"]) not in seen:
                seen.add((c["page"], c["clause"]))
                uniq.append(c)
        items.append({**it, "citations": uniq})
    return {**out, "items": items, "turns": len(history), "trace": trace}


def customer_script(history, customer_id, turn=None):
    """고객에게 읽어 줄 안내 멘트. turn(1부터)이 없으면 가장 최근 답변 턴을 쓴다. 쪽·조항은 해당 턴의 검증된 인용에서 코드가 붙인다."""
    ok = [i for i, h in enumerate(history, 1) if h["status"] in ("answered", "partial")]
    if turn is None:
        turn = ok[-1] if ok else None
    if turn not in ok:
        return None
    h, trace = history[turn - 1], []
    out = llm.call_json("고객 안내 멘트", P.SCRIPT_SYSTEM, P.build_script_user(h, tools.CONTRACTS.get(customer_id)),
                        P.SCRIPT_SCHEMA, trace, max_tokens=900)
    pages = sorted({c["page"] for c in h["citations"]})
    return {**out, "turn": turn, "question": h["question"], "status": h["status"], "pages": pages, "trace": trace}


def save_summary(summary, customer_id, directory):
    """요약을 data/summaries/에 JSON으로 저장한다(상담 기록 보관). 파일 경로를 돌려준다."""
    import datetime
    import json
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{customer_id or 'none'}.json"
    path = directory / name
    contract = tools.CONTRACTS.get(customer_id) or {}
    body = {k: v for k, v in summary.items() if k != "trace"}
    path.write_text(json.dumps({"saved_at": datetime.datetime.now().isoformat(timespec="seconds"), "customer_id": customer_id,
                                "customer": contract.get("customer", ""), **body}, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
