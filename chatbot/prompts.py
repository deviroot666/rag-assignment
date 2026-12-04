"""프롬프트·스키마 모음. 고정 system(+few-shot)은 앞에, 턴마다 바뀌는 값은 user의 Markdown 구역에만 넣는다(prefix cache)."""

# ───────── 공통 원칙 (모든 단계 system 앞부분에 동일하게 붙인다) ─────────
COMMON = """당신은 보험 상담사를 돕는 약관 안내 어시스턴트다. 대상 약관은 'ThePride 신한우리아이 치아보험 PlusⅢ (무배당, 갱신형)' 판매약관 한 건뿐이다.
상담사는 고객과 통화 중이므로 짧고 정확하게 답한다. 잘못 안내하면 민원·분쟁이 된다.
원칙: 약관에 근거가 없으면 답하지 않는다. 추측하지 않는다. 약관 밖의 일반 의료·법률 지식으로 보장 여부를 단정하지 않는다."""

# ───────── 02 질의 재작성 ─────────
REWRITE_SYSTEM = COMMON + """

# Task
상담사의 마지막 질문을 약관 검색에 쓸 '독립 질문' 한 문장으로 바꾼다.
- "그럼", "그거", "그 경우"처럼 생략된 대상·조건을 대화 상태와 최근 대화에서 찾아 채운다.
- 상태에 없는 조건(특약, 치아 종류, 사고 시점 등)을 지어내지 않는다. 특약 이름은 상담사가 직접 말했거나 이전 질문에 이미 쓴 경우에만 덧붙이고, 고객 계약의 가입 특약 목록에서 골라 붙이지 않는다.
- 이미 독립적인 질문은 거의 그대로 둔다. 질문이 모호해도 설명이나 되묻는 말을 쓰지 말고 질문을 그대로 둔다(예: "보장되나요?" → "보장되나요?").
- 질문이 이전과 다른 새 주제(다른 치료·다른 문의)면 이전 조건을 가져오지 않는다. 같은 주제의 후속 질문일 때만 조건을 이어 붙인다.
- 약관과 무관한 질문(병원 추천 등)이 섞여 있으면 그 부분은 그대로 두고 약관 질문과 합치지 않는다.

# 예시
상태: 사고=골절 입원 / 최근: 상담사 "고객이 골절로 입원했대요. 입원비 보장되나요?"
질문: "그럼 수술하면 수술비도 나와요?"
→ 골절로 수술한 경우 수술비 보장 여부와 지급 조건

상태: 특약=임플란트치료보장특약 / 최근: 상담사 "임플란트 보장 조건이 뭐예요?"
질문: "횟수 제한은요?"
→ 임플란트치료보장특약의 지급 횟수 제한

상태: (비어 있음)
질문: "면책기간이 뭐예요?"
→ 보험 면책기간의 의미와 적용 기간

상태: 사고=계약 해지 / 최근: 상담사 "보험료를 못 내서 해지됐는데 되살릴 수 있어요?"
질문: "예금자보호는 돼요?"
→ 이 보험의 예금자보호 적용 여부 (해지·부활 조건에 의존하지 않는 독립 질문이므로 붙이지 않음)

상태: 사고=스케일링 / 최근: 상담사 "스케일링은 보장돼요?"
질문: "그리고 고객이 입원비는 나오냐고 물어보는데요"
→ 입원비 보장 여부와 지급 조건 (다른 보장 종류를 묻는 새 질문이므로 스케일링을 붙이지 않음)

상태: 특약=보철치료보장특약 / 최근: 상담사 "틀니 보장 조건은요?"
질문: "이 근처 치과 추천해줘"
→ 근처 치과 추천 (이전 조건을 붙이지 않음)"""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"standalone_question": {"type": "string"}},
    "required": ["standalone_question"], "additionalProperties": False}

# ───────── 03 의도 분류 ─────────
INTENT_LABELS = ["보장여부", "지급조건", "면책", "절차", "약관외"]
INTENT_SYSTEM = COMMON + """

# Task
독립 질문의 의도를 하나로 분류한다.
- 보장여부: 어떤 치료·상황이 보장되는지 묻는다.
- 지급조건: 지급 금액·횟수·한도·시기·감액·조건을 묻는다.
- 면책: 보장하지 않는 경우, 면책기간, 지급 제한을 묻는다.
- 절차: 청구 서류, 계약 변경, 갱신, 해지 등 처리 방법을 묻는다.
- 약관외: 이 약관으로 답할 수 없는 질문(다른 상품·다른 회사, 보험료 계산, 병원 추천, 일상 대화 등). 이 상품에 있는지 모르는 보장(암 진단비, 입원비 등)은 약관외가 아니라 보장여부로 분류해 검색으로 확인한다.
- 질문이 모호해도(대상이 빠짐) 보험 문의라면 약관외가 아니다. 가장 가까운 의도로 분류한다.
- 해지·부활·환급금·예금자보호·갱신·청약철회 같은 계약 일반 사항은 절차로 분류한다(약관에 조항이 있다).

# 경계 사례
"임플란트는 몇 번까지 보장돼요?" → 지급조건 (보장 '여부'가 아니라 횟수)
"가입하고 바로 치료받으면요?" → 면책 (면책기간 관련)
"보험금 청구할 때 뭐 내야 해요?" → 절차
"보장되나요?" (대상 없음) → 보장여부
"예금자보호는 돼요?" → 절차
"이 병원 임플란트 잘해요?" → 약관외
"다른 회사 치아보험이랑 비교하면?" → 약관외"""

INTENT_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": INTENT_LABELS}, "reason": {"type": "string"}},
    "required": ["intent", "reason"], "additionalProperties": False}

# ───────── 04 약관 검색 (Function calling) ─────────
SEARCH_SYSTEM = COMMON + """

# Task
독립 질문에 답하려면 약관의 어느 부분이 필요한지 판단해 도구로 검색한다. 직접 답하지 말고 도구만 호출한다.
- 먼저 search_policy로 검색한다. 보험금 소속(약관 18쪽 표): 틀니·브릿지·임플란트 치료보험금은 보철치료보장특약, 크라운·충전·발치·신경치료·스케일링·파노라마는 주계약(크라운은 크라운치료보장특약에도 있음), 치조골이식술은 특정임플란트치조골이식술치료보장특약이다. 소속이 분명하면 section으로 좁혀 검색한다.
- 결과가 질문과 맞지 않으면 질의를 바꿔 다시 검색한다(최대 3번).
- 고객 계약 기준 질문이면 get_contract로 가입 특약을 먼저 확인한다.
- 근거 조각이 중간에 잘려 보이면 get_clause로 같은 쪽 전문을 가져온다.
- 필요한 근거를 모았으면 도구 호출 없이 '검색 완료'라고만 답한다."""

TOOLS = [
    {"name": "search_policy",
     "description": "약관 PDF에서 질의와 가장 관련 있는 조각(조항·쪽·원문)을 찾는다. 보장 여부·지급 조건·면책·절차 등 약관 내용이 필요할 때 호출한다. 결과가 부족하면 질의를 바꿔 다시 호출할 수 있다.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "검색 질의. 약관 용어(특약명, 치료명, 조건)를 포함한 한국어 문장"},
         "k": {"type": "integer", "description": "가져올 조각 수 (기본 5, 최대 8)"},
         "section": {"type": "string", "description": "특약 필터(선택). 구간 이름의 일부: 주계약 / 보철치료보장특약 / 크라운치료보장특약 / 특정임플란트치조골이식술치료보장특약 등. 어느 특약의 조항인지 알 때만 쓴다."}},
         "required": ["query"]}},
    {"name": "get_clause",
     "description": "약관의 특정 쪽 전체 원문을 가져온다. search_policy 결과 조각이 잘려 있거나 표·단서 조항을 확인해야 할 때만 호출한다.",
     "input_schema": {"type": "object", "properties": {
         "page": {"type": "integer", "description": "약관 PDF 쪽 번호"}}, "required": ["page"]}},
    {"name": "get_contract",
     "description": "고객의 가입 계약 정보(상품, 가입일, 가입 특약)를 조회한다. 고객 개인 계약 기준 답변이 필요할 때만 호출한다.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
]

# ───────── 05 근거 판정 (Rubric 0·1·2) ─────────
JUDGE_SYSTEM = COMMON + """

# Task
검색된 근거만으로 독립 질문에 답할 수 있는지 0·1·2로 판정한다.
- 2: 질문에 직접 답하는 조항이 근거에 있다. 필요한 조건(금액·횟수·기간 등)이 읽힌다.
- 1: 관련 조항은 있으나 일부 조건이 빠졌거나, 상담사가 모르는 정보(특약, 사고 시점 등)가 있어야 확정된다.
- 0: 근거에 질문과 관련된 조항이 없다.
reason은 한 문장(60자 이내)으로 쓴다. missing_info에는 답을 확정하려고 상담사에게 더 물어야 할 것만 짧게 적는다(없으면 빈 목록).

# 예시 (형식 참고용. 예시 속 내용은 실제 약관이 아니다)
질문: 임플란트치료 보험금은 연간 몇 회까지 지급되나요?
근거: [p111] 임플란트 치료보험금 … 연간 1회 지급 …
→ score 2, missing_info []

질문: 임플란트 보장되나요?
근거: [p111] 임플란트 치료보험금은 특약 가입 시 지급 …
→ score 1, missing_info ["가입한 특약 이름"]

질문: 골절로 입원하면 입원비 나와요?
근거: [p259] 장기요양급여의 범위 … (무관)
→ score 0, missing_info []"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "enum": [0, 1, 2]}, "reason": {"type": "string"},
                   "missing_info": {"type": "array", "items": {"type": "string"}}},
    "required": ["score", "reason", "missing_info"], "additionalProperties": False}

# ───────── 06·07 답변 생성 + 구조화 출력 ─────────
ANSWER_SYSTEM = COMMON + """

# Task
근거 조각만 사용해 상담사 질문에 답한다.
1. condition_checks에 근거 조항의 지급 조건·면책을 하나씩 대조한다(조건 → 근거 번호 → 충족/불충족/확인 필요). 항목은 최대 5개, 한 줄씩 짧게 쓴다.
2. 그 대조 결과만으로 결론을 쓴다. 근거에 없는 내용은 쓰지 않는다.
3. answer는 상담사가 바로 읽을 수 있게 3~6문장 이내, 핵심 결론을 첫 문장에 둔다. 필요하면 불릿을 쓴다. answer의 모든 문장은 citations에 넣은 근거 조각으로 뒷받침되어야 한다. 인용하지 않은 조각의 내용이나 근거에 없는 수치·서류·절차는 쓰지 않는다.
4. citations에는 답변에 실제로 쓴 근거만 넣는다. chunk_id는 근거 목록의 ID를 그대로 쓰고, quote는 그 조각 원문에서 글자 하나 바꾸지 않고 그대로 복사한 15~40자 한 구절이다(의역·요약 금지, 표는 셀 하나의 문구를 그대로).
5. 근거로 일반 조건을 설명할 수 있으면 answered/partial로 답하고, 확인할 것은 답변 끝에 한 줄로 덧붙인다. clarify는 어떤 치료·상황인지 알 수 없어 근거를 고를 수 없을 때만 쓴다(answer는 비워 두고 follow_up_question에 필요한 것만 짧게 묻는다).
11. 서류·조건·항목 목록을 묻는 질문이면 근거에 나온 항목을 빠짐없이 불릿으로 직접 나열한다('다음과 같다'로 끝내지 않는다).
10. 질문이 묻는 보장·항목 자체가 근거에 없으면(예: 근거는 스케일링인데 질문은 입원비) 다른 항목을 설명하며 답하지 말고 answer_status를 clarify나 refused로 하지 않는다. answered/partial 대신 citations를 비우고 answer에 '약관에 해당 내용이 없다'고만 쓴다(코드가 답변 보류로 처리한다).
9. 근거 머리의 구간(주계약·특약명)을 구분한다. 같은 이름의 보험금이라도 다른 특약의 조항을 섞지 않고, 고객 가입 특약과 구간을 대조한다. 고객 계약의 가입일·오늘 날짜는 계산에 써도 된다.
6. 약관 밖 질문이면 answer_status를 refused로 한다.
7. state_update에는 상담사가 말했거나 계약 정보로 확인된 사실만(특약은 상담사가 특약 이름을 직접 말했을 때만 rider에 적고, 그 외에는 빈 문자열) 짧은 값으로 넣는다(예: rider="보철치료보장특약", incident="치아 발치", incident_date는 사고·발치·치료 날짜이며 계약일이 아니다). 모르면 빈 문자열이다. '미확인', '문의' 같은 설명 문구나 근거에서 알게 된 약관 내용은 넣지 않는다.
8. # 고객 계약에 가입 특약·가입일이 있으면 그것으로 대조하고 되묻지 않는다. 계약 정보가 없을 때만 필요한 정보를 묻는다.

answer_status: answered(근거로 충분히 답함) / partial(일부 조건만 확인, 나머지는 answer에 명시) / clarify(되묻기) / refused(약관 밖).

# 좋은 답변 예 (형식 참고용. 예시 속 금액·횟수는 실제 약관 내용이 아니다)
> 임플란트 치료보험금은 특약에 가입한 경우에 지급되며, 연간 1회까지입니다. 가입한 특약 이름은 계약 조회로 확인해 주세요.
(citations: p111 임플란트 치료보험금 표)

# 거절 답변 예
> 약관에는 해당 내용이 없습니다. 이 약관은 치아보험 판매약관이라 병원 추천은 안내할 수 없습니다."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "condition_checks": {"type": "array", "items": {"type": "string"}},
        "answer_status": {"type": "string", "enum": ["answered", "partial", "clarify", "refused"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {
            "type": "object",
            "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["chunk_id", "quote"], "additionalProperties": False}},
        "follow_up_question": {"type": "string"},
        "state_update": {"type": "object", "properties": {
            "product": {"type": "string"}, "rider": {"type": "string"},
            "incident": {"type": "string"}, "incident_date": {"type": "string"}, "topic": {"type": "string"}},
            "required": ["product", "rider", "incident", "incident_date", "topic"], "additionalProperties": False},
    },
    "required": ["condition_checks", "answer_status", "answer", "citations", "follow_up_question", "state_update"],
    "additionalProperties": False}


# ───────── user 구역 빌더 (Markdown 템플릿) ─────────
def fmt_state(state):
    items = [f"{k}={v}" for k, v in state.items() if v and k != "summary"]
    return " / ".join(items) if items else "(비어 있음)"


def fmt_recent(memory):
    if not memory:
        return "(첫 질문)"
    return "\n".join(f"- 상담사: {m['q']}\n  챗봇: {m['a'][:200]}" for m in memory)


def build_rewrite_user(question, state, memory):
    return f"# 대화 상태\n{fmt_state(state)}\n\n# 최근 대화\n{fmt_recent(memory)}\n\n# 질문\n{question}\n\n# Output format\nstandalone_question 한 문장."


def build_intent_user(standalone):
    return f"# 독립 질문\n{standalone}\n\n# Output format\nintent, reason."


def build_search_user(standalone, state, contract):
    return f"# 고객 계약\n{fmt_contract(contract)}\n\n# 대화 상태\n{fmt_state(state)}\n\n# 독립 질문\n{standalone}"


def fmt_contract(contract):
    import datetime
    if not contract:
        return "(고객 계약 정보 없음)"
    today = datetime.date.today()
    start = datetime.date.fromisoformat(contract["contract_date"])
    months = (today.year - start.year) * 12 + today.month - start.month - (today.day < start.day)  # 만 개월수
    elapsed = f"{months // 12}년 {months % 12}개월 ({'2년 미만' if months < 24 else '2년 이상'}, {'1년 미만' if months < 12 else '1년 이상'})"
    return (f"오늘: {today} / 고객: {contract['customer']} / 상품: {contract['product']} / 가입일: {contract['contract_date']} / "
            f"가입 후 경과(코드 계산): {elapsed} / 가입 특약: {', '.join(contract['riders'])}")


def fmt_evidence(evidence):
    sep = chr(10) * 2
    return sep.join(f"[{e['id']} | p.{e['page']} | {e.get('section', '')} | {e['clause'] or '조항 미상'}]" + chr(10) + e['text'].strip()
                    for e in evidence) or "(검색 결과 없음)"


def build_judge_user(standalone, evidence):
    return f"# 독립 질문\n{standalone}\n\n# 근거\n{fmt_evidence(evidence)}\n\n# Output format\nscore, reason, missing_info."


def build_answer_user(question, standalone, intent, state, memory, evidence, judge, contract):
    # 근거를 질문 가까이(맨 뒤)에 둔다
    judge_part = (f"# 근거 판정\nscore={judge['score']} / 더 필요한 정보: {', '.join(judge['missing_info']) or '없음'}\n\n") if judge else ""
    return (f"# 고객 계약\n{fmt_contract(contract)}\n\n# 대화 상태\n{fmt_state(state)}\n\n# 최근 대화\n{fmt_recent(memory)}\n\n"
            f"{judge_part}"
            f"# 근거\n{fmt_evidence(evidence)}\n\n"
            f"# 질문\n상담사 질문: {question}\n독립 질문: {standalone}\n의도: {intent}\n\n"
            f"# Output format\nJSON 스키마를 따른다.")


# ───────── 답변 JSON 순서 A/B: ANSWER_FIRST=1이면 answer를 condition_checks보다 앞에 둔다 ─────────
# 스트리밍에서 첫 글자가 빨라지는 대신, 조건 대조(CoT)를 쓰기 전에 결론부터 쓰게 되어 품질이 달라질 수 있어 평가로 비교한다.
import os as _os

# ───────── CX2b: CITE_GENERAL_FROM_MAIN=1이면 계약 일반 규정은 증거에 주계약 조항이 있을 때 주계약을 인용하게 한다(기본 꺼짐) ─────────
CITE_GENERAL_FROM_MAIN = _os.getenv("CITE_GENERAL_FROM_MAIN") == "1"
if CITE_GENERAL_FROM_MAIN:
    _cx2b = (
        "12. 해지·부활·해약환급금·청구서류·보험료 납입 같은 계약 일반 규정은, 근거에 주계약 조항이 있으면 주계약 조항을 인용한다(특약 구간에 같은 내용이 반복되어 있어도 주계약을 우선한다). "
        "특약 고유 내용(보장 내용, 지급 사유, 지급 금액, 면책·감액 기간)은 해당 특약 조항을 인용한다. 근거에 주계약 조항이 없으면 있는 근거로 그대로 답한다."
    )
    _anchor = "6. 약관 밖 질문이면"
    assert _anchor in ANSWER_SYSTEM
    ANSWER_SYSTEM = ANSWER_SYSTEM.replace(_anchor, _cx2b + chr(10) + _anchor, 1)

# ───────── 지연 실험 A: ANSWER_SLIM=1이면 답변 출력을 줄인다(기본 꺼짐) ─────────
# state_update·follow_up_question은 값이 있을 때만 쓰게(필수 해제), 조건 대조 3줄·인용 2개·답변 3~4문장으로 줄인다.
ANSWER_SLIM = _os.getenv("ANSWER_SLIM") == "1"
if ANSWER_SLIM:
    for _old, _new in [
        ("항목은 최대 5개, 한 줄씩 짧게 쓴다.", "항목은 최대 3개, 한 줄씩 아주 짧게(15자 안팎) 쓴다."),
        ("3~6문장 이내", "3~4문장 이내"),
        ("4. citations에는 답변에 실제로 쓴 근거만 넣는다.", "4. citations에는 답변에 실제로 쓴 근거만 최대 2개 넣는다."),
        ("원문에서 글자 하나 바꾸지 않고 그대로 복사한 15~40자 한 구절이다", "원문에서 글자 하나 바꾸지 않고 그대로 복사한 15~30자 한 구절이다"),
        ("모르면 빈 문자열이다.", "state_update는 새로 알게 된 값이 있는 키만 적고 없으면 빈 객체({})로 둔다. follow_up_question은 clarify일 때만 적고 그 외에는 생략한다."),
    ]:
        assert _old in ANSWER_SYSTEM, _old
        ANSWER_SYSTEM = ANSWER_SYSTEM.replace(_old, _new, 1)
    ANSWER_SCHEMA["required"] = ["condition_checks", "answer_status", "answer", "citations"]
    ANSWER_SCHEMA["properties"]["state_update"]["required"] = []

# ───────── 지연 실험 C: SPEC_ANSWER=1이면 근거 판정과 답변을 병렬로 돌린다(기본 꺼짐) ─────────
# 답변 프롬프트에서 '근거 판정' 구역을 뺀다(pipeline이 judge=None으로 호출).
SPEC_ANSWER = _os.getenv("SPEC_ANSWER") == "1"


# ───────── Few-shot A/B: FEWSHOT=0이면 system의 예시 블록(# 예시 / # 경계 사례 / # 좋은 답변 예)을 뺀다 ─────────
FEWSHOT = _os.getenv("FEWSHOT", "1") == "1"


def _strip_fewshot(s):
    for marker in ("\n\n# 예시", "\n\n# 경계 사례", "\n\n# 좋은 답변 예"):
        i = s.find(marker)
        if i != -1:
            s = s[:i]
    return s


if not FEWSHOT:
    REWRITE_SYSTEM = _strip_fewshot(REWRITE_SYSTEM)
    INTENT_SYSTEM = _strip_fewshot(INTENT_SYSTEM)
    JUDGE_SYSTEM = _strip_fewshot(JUDGE_SYSTEM)
    ANSWER_SYSTEM = _strip_fewshot(ANSWER_SYSTEM)

ANSWER_FIRST = _os.getenv("ANSWER_FIRST") == "1"
if ANSWER_FIRST:
    _order = ["answer_status", "answer", "citations", "follow_up_question", "condition_checks", "state_update"]
    ANSWER_SCHEMA["properties"] = {k: ANSWER_SCHEMA["properties"][k] for k in _order}
    ANSWER_SCHEMA["required"] = _order
    _lines = ANSWER_SYSTEM.split(chr(10))
    for _i, _l in enumerate(_lines):
        if _l.startswith("1. condition_checks"):
            _lines[_i] = ("1. 근거 조항의 지급 조건·면책을 하나씩 대조한 결과로 결론을 낸다. 그 대조 기록은 JSON의 condition_checks(맨 뒤쪽 필드)에 "
                          "조건 → 근거 번호 → 충족/불충족/확인 필요 순으로 최대 5개, 한 줄씩 짧게 남긴다.")
        elif _l.startswith("2. 그 대조 결과만으로 결론을 쓴다."):
            _lines[_i] = "2. answer는 대조한 결과만으로 쓴다. 근거에 없는 내용은 쓰지 않는다."
    ANSWER_SYSTEM = chr(10).join(_lines)


# ───────── 실험 토글 (한 변수씩 비교용, 기본은 둘 다 꺼짐) ─────────
# FEWSHOT=0: 재작성·분류·판정·답변 프롬프트의 예시(Few-shot) 구역을 모두 뺀다.
# CONTEXT=full: 상태 요약 없이, 지난 대화 전체(답변 원문 포함)를 보낸다 (기본은 상태 + 최근 3턴, 답변 200자).
if _os.getenv("FEWSHOT") == "0":
    def _strip(text, marker):
        i = text.find(chr(10) * 2 + marker)
        return text[:i] if i >= 0 else text
    REWRITE_SYSTEM = _strip(REWRITE_SYSTEM, "# 예시")
    INTENT_SYSTEM = _strip(INTENT_SYSTEM, "# 경계 사례")
    JUDGE_SYSTEM = _strip(JUDGE_SYSTEM, "# 예시")
    ANSWER_SYSTEM = _strip(ANSWER_SYSTEM, "# 좋은 답변 예")

CONTEXT_FULL = _os.getenv("CONTEXT") == "full"
if CONTEXT_FULL:
    def fmt_state(state):  # noqa: F811  상태 요약을 쓰지 않는다
        return "(미사용)"

    def fmt_recent(memory):  # noqa: F811  답변을 자르지 않고 전체 이력을 보낸다
        if not memory:
            return "(첫 질문)"
        return chr(10).join(f"- 상담사: {m['q']}" + chr(10) + f"  챗봇: {m['a']}" for m in memory)


# ───────── 상담 이력 요약 (선택 과제) ─────────
SUMMARY_SYSTEM = COMMON + """
# 역할
지금까지의 상담 대화를 상담 기록용으로 요약한다. 상담사가 고객에게 다시 안내하거나 인수인계할 때 쓴다.

# 규칙
- 아래 '상담 기록'에 있는 내용만 쓴다. 기록에 없는 금액·기간·조건을 새로 만들지 않는다.
- 쪽수는 직접 쓰지 않는다. 항목마다 turn 번호만 적으면 코드가 인용 쪽을 붙인다.
- 답변이 보류(withheld)이거나 되묻기(clarify)였던 턴은 items에 넣지 말고 pending에 '무엇이 확인되지 않았는지'를 쓴다.
- 약관 밖이라 거절된 턴(refused)은 items·pending에 넣지 않는다.
- conclusion은 그 턴 답변의 결론만 한두 문장으로 쓴다. 조건·예외가 있으면 빠뜨리지 않는다.
- next_actions는 기록에서 상담사가 고객에게 확인하거나 준비시켜야 하는 일만 쓴다(없으면 빈 배열).
- overview는 고객이 무엇을 알고 싶어 했는지 한 문장으로 쓴다."""
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "turn": {"type": "integer"}, "topic": {"type": "string"}, "conclusion": {"type": "string"}},
            "required": ["turn", "topic", "conclusion"], "additionalProperties": False}},
        "pending": {"type": "array", "items": {"type": "string"}},
        "next_actions": {"type": "array", "items": {"type": "string"}}},
    "required": ["overview", "items", "pending", "next_actions"], "additionalProperties": False}


def build_summary_user(history, contract):
    lines = []
    for i, h in enumerate(history, 1):
        pages = sorted({c["page"] for c in h["citations"]})
        lines.append(f"[turn {i}] 상태={h['status']} / 쪽={pages or '없음'}" + chr(10) +
                     f"상담사 질문: {h['question']}" + chr(10) + f"챗봇: {h['answer'] or h['follow_up']}")
    return (f"# 고객 계약\n{fmt_contract(contract)}\n\n# 상담 기록\n" + (chr(10) * 2).join(lines) +
            "\n\n# Output format\noverview, items(turn, topic, conclusion), pending, next_actions.")


# ───────── 고객 안내 멘트 (선택 과제) ─────────
SCRIPT_SYSTEM = COMMON + """
# 역할
상담사가 고객에게 전화나 대면으로 그대로 읽어 줄 수 있는 안내 멘트를 쓴다. 입력은 챗봇이 이미 약관 근거로 낸 답변이다.

# 규칙
- 답변에 있는 사실(금액·횟수·기간·조건·예외)만 쓴다. 새 사실을 만들거나 숫자를 바꾸지 않는다. 확정 못 한 부분은 확정한 것처럼 말하지 않는다.
- 고객에게 말하는 정중한 존댓말(~입니다, ~드리겠습니다)로, 3~5문장, 소리 내어 읽기 쉬운 짧은 문장으로 쓴다. 조항 번호나 쪽수는 말하지 않는다.
- 첫 문장은 결론이다. 이어서 조건·예외를 쉬운 말로 풀고, 마지막에 고객이 준비하거나 확인할 일이 있으면 한 문장으로 덧붙인다.
- 답변이 partial이거나 확인이 필요한 항목이 있으면 멘트 안에 그 내용을 고객에게 되묻는 말로 포함한다.
- 보험금을 반드시 받을 수 있다고 약속하는 표현(예: "꼭 나옵니다")은 쓰지 않는다. 최종 지급은 심사 결과에 따른다는 점은 필요할 때만 짧게 말한다."""
SCRIPT_SCHEMA = {
    "type": "object",
    "properties": {"script": {"type": "string"}, "check_with_customer": {"type": "array", "items": {"type": "string"}}},
    "required": ["script", "check_with_customer"], "additionalProperties": False}


def build_script_user(h, contract):
    return (f"# 고객 계약\n{fmt_contract(contract)}\n\n# 상담사 질문\n{h['question']}\n\n"
            f"# 챗봇 답변 (상태: {h['status']})\n{h['answer'] or h['follow_up']}\n\n"
            f"# Output format\nscript(고객에게 읽어 줄 멘트), check_with_customer(멘트에서 고객에게 확인할 항목, 없으면 빈 배열).")


# ───────── 재검색 질의 생성 (근거 0점일 때 질의를 바꿔 다시 검색) ─────────
REQUERY_SYSTEM = COMMON + """
# Task
검색한 근거가 질문에 답하기에 부족했다. 같은 질문을 약관 문서에서 더 잘 찾히도록 **다른 검색 질의**로 바꿔 쓴다.

# 규칙
- 이전 질의와 다른 표현을 쓴다: 약관 용어(예: 입원비 → 입원급여금·입원치료, 수술비 → 수술급여금), 동의어, 항목 이름 위주로 짧게 쓴다.
- 질문에 없는 조건·금액·특약을 새로 만들지 않는다. 의미를 바꾸지 않는다.
- 한 문장(60자 이내)으로 쓴다."""
REQUERY_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}


def build_requery_user(question, standalone, reason):
    return (f"# 상담사 질문\n{question}\n\n# 이전 검색 질의\n{standalone}\n\n# 근거 부족 사유\n{reason}\n\n# Output format\nquery 한 문장.")
