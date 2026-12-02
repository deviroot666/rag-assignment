# 보험 상담사용 멀티턴 RAG 챗봇

상담사가 고객과 통화하면서 약관을 바로 찾고 안내하는 웹 챗봇. **약관에 근거가 없으면 답하지 않고, 모든 답변에 조항(구간)·쪽을 인용한다.**
대상 약관: ThePride 신한우리아이 치아보험 PlusⅢ (무배당, 갱신형) 판매약관 294쪽.

## 실행 방법
1. 파이썬 환경: `rag\contest\.venv-gpu` (torch + sentence-transformers, GPU 있으면 재순위를 GPU로 실행). 추가 패키지: fastapi, anthropic, python-dotenv, openpyxl, uvicorn.
2. API 키: `rag\.env`에 `CLAUDE_API_KEY=...` (Claude 호출은 모두 `claude-haiku-5-5`).
3. 데이터: `data\chunks.json`(약관 청크 772개), 첫 실행 때 `data\chunk_emb.npy`를 자동 생성한다. 약관 파생 데이터라 git에는 올리지 않는다.
4. 서버 실행 (모델 로드에 약 50초):
```powershell
cd chatbot
..\contest\.venv-gpu\Scripts\python.exe -m uvicorn app:app --port 8100
```
5. 브라우저에서 http://localhost:8100 접속 → 고객(데모 계약)을 고르고 질문한다.
6. 터미널 점검: `python cli_test.py C001` / 평가: `python eval\run_eval.py --note "변경 내용"`

## 구조
| 파일 | 역할 |
|---|---|
| `app.py` | FastAPI. `/api/start`(새 대화), `/api/chat`(SSE로 단계 진행 + 결과), `/api/customers`. API 키·모델 호출·도구 실행은 전부 서버 |
| `pipeline.py` | 한 턴 처리 8단계, 인용 검증, 상태 갱신 |
| `prompts.py` | 단계별 system 프롬프트, Few-shot, JSON 스키마, Markdown user 빌더 |
| `llm.py` | Haiku 5.5 호출 래퍼(구조화 출력, system prefix cache, 단계별 지연·토큰 기록) |
| `tools.py` | LLM이 호출하는 도구 실행부 `search_policy`·`get_clause`·`get_contract` |
| `retriever.py` | 대회 run02 검색: e5-small 벡터 Top-30 → bge-reranker-v2-m3 재순위 → Top-K. 특약 구간(목차 기준)과 특약 필터 |
| `static/chat.html` | 웹 화면: 대화, 상태 칩, 인용 버튼, 근거 원문 패널(인용문 하이라이트), 처리 과정·토큰·캐시 표시 |
| `data/contracts.json` | 데모용 가상 고객 계약 2건 |
| `eval/` | 시나리오(`scenarios.json` dev 24턴, `scenarios_holdout.json` 12턴), `run_eval.py`, `cache_check.py`, `results/` |

## 한 턴의 8단계
| 단계 | 내용 | 기법 |
|---|---|---|
| 01 질문 입력 | 질문 + 대화 상태(상품·특약·사고·일자·주제) + 최근 3턴 + 고객 계약 | Context Engineering |
| 02 질의 재작성 | "그럼", "그거"를 채워 검색용 독립 질문으로 | Prompt Chaining, Few-shot |
| 03 의도 분류 | 보장여부·지급조건·면책·절차·약관외 (검색과 병렬 실행) | 분류 + 경계 사례 Few-shot |
| 04 약관 검색 | LLM이 도구를 고르고 앱이 실행. 호출 4회 상한, 특약 필터 | Function calling |
| 05 근거 판정 | 근거로 답할 수 있는지 0·1·2. 0점이면 원 질문으로 재검색 후 재판정, 그래도 0이면 보류 | Rubric, 정보 부족 처리 |
| 06 답변 생성 | 지급 조건을 하나씩 대조(condition_checks)한 뒤 결론 | CoT, Markdown 템플릿 |
| 07 구조화 출력 | 답변·인용·answer_status·되묻기·state_update를 JSON Schema로 고정 | Structured Outputs |
| 08 화면 | 근거 원문·쪽·구간 표시, 상태 칩, 처리 과정 | |

- `answer_status`: `answered`(근거 답변) / `partial`(일부 확인) / `clarify`(되묻기) / `refused`(약관 밖) / `withheld`(답변 보류)
- 코드가 직접 막는 것: 인용 없는 답변은 `withheld`로 바꾼다. 쪽·구간은 LLM이 아니라 근거 목록에서 채우고, 인용문이 원문에 있는지(공백·표 기호 무시, 2-gram 85%) 검증해 화면에 표시한다.
- 1주차 기법 대응: System/User 분리(상담 원칙은 system, 질문·상태·근거는 user), Markdown 템플릿(`# 근거 / # 대화 상태 / # Output format`), Few-shot, Decomposition·Chaining, CoT, Rubric, 정보 부족 처리, Structured Outputs, Function calling, Context Engineering(상태 요약 + 최근 3턴 + 근거만 전송, 근거는 질문 바로 앞), Prefix cache.

## 사용 모델
- LLM: `claude-haiku-5-5` 전 단계 (`thinking` 끔, 사고는 스키마의 condition_checks로 대체)
- 임베딩: `intfloat/multilingual-e5-small`, 재순위: `BAAI/bge-reranker-v2-m3` (대회 run02와 같은 구성, GPU fp16 약 1초)

## 프롬프트 위치
`prompts.py`: `REWRITE_SYSTEM`, `INTENT_SYSTEM`, `SEARCH_SYSTEM`+`TOOLS`, `JUDGE_SYSTEM`, `ANSWER_SYSTEM`과 각 `*_SCHEMA`, `build_*_user`. 고정 system은 모든 호출에서 동일하게 두고, 턴마다 바뀌는 값은 user 구역에만 넣는다(prefix cache).

## 평가와 개선 히스토리
`eval/run_eval.py`가 시나리오를 실제 파이프라인으로 돌려 규칙 채점(상태·인용 쪽·핵심 사실·재작성)과 Haiku 루브릭 채점(근거 충실도·완결성 0~2)을 하고 `eval/results/history.csv`(실행당 1행), `detail.csv`(턴별), `history.xlsx`에 누적한다. `--note`는 필수.

| run | 세트 | 종합 통과 | 근거 충실도 | 완결성 | 인용 일치 | 평균 지연 | 변경 |
|---|---|---|---|---|---|---|---|
| v1 | dev 24턴 | 0.708 | 1.24 | 1.47 | 0.852 | 11.0s | 기준선(계약 정보 주입, 의도·검색 병렬) |
| v2 | dev | 0.833 | 1.53 | 1.63 | 0.767 | 16.5s | 특약 구간 라벨·특약 필터, 의도·재작성·되묻기 규칙, 채점기에 계약 정보 제공 |
| v3 | dev | 0.792 | 1.65 | 1.60 | 0.938 | 10.3s | 재작성 특약 임의 추가 금지, 답변은 인용 근거로만, 인용 원문 복사·2-gram 검증 |
| v4 | dev | 0.875 | 1.72 | 1.50 | 0.964 | 10.0s | 새 보장 종류 질문은 이전 치료와 합치지 않음, 근거에 없는 항목은 보류 |
| v5 | dev | 1.000 | 1.75 | 1.55 | 0.957 | 10.5s | 근거 0점이면 원 질문으로 재검색, 목록 질문은 항목 나열, 독립 질문 재작성 예시 |
| 홀드아웃 | holdout 12턴 | 0.833 | 1.60 | 1.70 | 0.967 | 9.9s | v5 코드, 튜닝에 사용하지 않음 |
| 홀드아웃 재측정 | holdout 12턴 | 0.750 | 1.80 | 1.60 | - | 9.9s | 같은 코드·같은 세트. 실행마다 1~2턴 흔들리는 잡음 확인 |

- 개선 과정에서 찾은 원인: 임플란트 보험금이 보철치료보장특약 소속인데 비슷한 문구의 다른 특약 조항이 섞임(→ 구간 라벨·특약 필터), 재작성이 계약의 특약을 임의로 붙임, 주제가 바뀌어도 이전 조건이 섞임, 모호한 질문이 약관 밖으로 분류됨, 인용하지 않은 근거를 답변에 사용.
- 홀드아웃은 12턴이라 표본이 작다. 튜닝 세트 1.0은 낙관적 수치이고, 실제 근거는 홀드아웃 0.75~0.83(12턴, 같은 코드 재측정)이다.
- dev 세트는 개선하면서 계속 보았고 정답 쪽 기준도 몇 번 보정했다(정당한 본문 조항 쪽 추가). 그래서 dev 1.0은 낙관적이고, 처음 보는 홀드아웃은 같은 코드 재측정 기준 0.75~0.83이 실제 수준에 가깝다. 홀드아웃의 오답은 보고만 했고 프롬프트를 고치는 데 쓰지 않았다.
- 홀드아웃 오답 3건: H1-2(충전 1년 내 50% 감액 — 부표 쪽을 인용하고 핵심 수치 누락), H1-3(파노라마 연간 1회 — 정의·보장개시 조항 쪽 인용), H2-1(청약철회 기한 — 충실도 0).

## 실험: 답변 JSON 순서 (스트리밍 첫 글자 vs 근거 대조 CoT)
스트리밍에서 첫 글자를 앞당기려고 `answer`를 `condition_checks`(조건 대조)보다 앞에 두는 변형(`ANSWER_FIRST=1`)을 같은 평가로 비교했다. 바꾼 것은 JSON 필드 순서와 그에 맞춘 프롬프트 문구 두 가지뿐이다.

| 설정 | 세트 | 종합 통과 | 근거 충실도 | 완결성 | 첫 글자 | 전체 |
|---|---|---|---|---|---|---|
| 기존(`condition_checks` 먼저) | 홀드아웃 12턴 | 0.833 | 1.64 | 1.45 | 9.1s | 10.2s |
| 새 순서(`answer` 먼저) | 홀드아웃 12턴 | 0.917 | 1.80 | 1.50 | 8.6s | 10.1s |
| 새 순서 | dev 24턴 | 0.958 | 1.68 | 1.58 | 7.9s | 9.8s |

- 첫 글자는 0.5초(홀드아웃) 정도만 빨라졌다. 전체 시간의 대부분이 답변 이전 단계(재작성·도구 선택·근거 판정)여서, 순서만으로는 체감 지연이 크게 줄지 않는다.
- 품질 차이는 잡음 범위다. 같은 코드(기존 순서)로 홀드아웃을 다시 돌리면 0.833에서 0.75로 바뀐다(12턴 기준 1~2턴). 12턴·24턴 표본으로는 두 순서의 우열을 가릴 수 없다.
- `answer`를 먼저 쓰면 `condition_checks`가 결론 뒤에 붙는 사후 설명이 되어 CoT(결론 전에 조건을 하나씩 대조)의 의미가 약해진다. 그래서 **기본값은 기존 순서(CoT 먼저)** 로 두고, 첫 글자를 앞당겨야 할 때 `ANSWER_FIRST=1`로 켠다.

## 1주차 공통 필수 조건 대조 (1주차 강의자료 68쪽)
| 조건 | 상태 | 구현 위치 |
|---|---|---|
| LLM API 호출, System·User 분리 | 충족 | `llm.py`, `prompts.py` |
| 주요 파라미터 설정 | 충족 | `model`, `max_tokens`, `system`, `thinking`(끔), `output_config.format`, `tools`, `stream`. `temperature`는 삭제된 파라미터라 쓰지 않음 |
| Markdown 템플릿, Few-shot, Decomposition·Chaining, CoT, Rubric, 정보 부족 처리 | 충족 | `prompts.py`, `pipeline.py` (재작성→분류→검색→판정→답변) |
| Structured Outputs, Function calling | 충족 | `*_SCHEMA`, `TOOLS`, `tools.py` |
| Context 선별·위치 배치·상태 관리, Prefix cache 배치 | 충족 | 상태+최근 3턴+근거만 전송, 고정 system 앞·가변값 user 뒤, hit 실측 |
| 여러 LLM 태스크 조합 | 충족 | 재작성·분류·도구 선택·판정·답변 5개 태스크 |
| 평가셋·지표, Python 자동 채점, CSV·Excel 관리 | 충족 | `eval/run_eval.py`, `history.csv·xlsx` |
| 품질·응답시간·비용 비교 | 충족(마지막 실행부터) | `history.csv`에 `model`·`prompt_ver`·`total_cost_usd`·`cost_per_turn_usd`·`cost_per_pass_usd`. v1~v5 실행은 비용이 기록되지 않았다 |
| Baseline 후 한 변수씩 바꿔 개선 | 부분 | v1~v5는 매번 여러 변수를 함께 바꿨다. 한 변수만 바꾼 실험은 위 답변 JSON 순서 1건이다. Few-shot·Context 비교는 아직 없다. 모델 비교는 `rag/CLAUDE.md`(Haiku 5.5만 사용) 때문에 하지 않는다 |

비용 예: 홀드아웃 12턴 전체 약 $0.022, 턴당 약 $0.0018, 통과 1턴당 약 $0.0024(평가용 루브릭 호출 $0.0017은 별도 기록, `eval_overhead_cost_usd`).

## Prefix cache 측정 (`eval/cache_check.py`, 6턴 연속, cold 시작)
고정 system(+도구 정의)에 `cache_control`을 걸었다. 측정은 `CACHE_SALT`로 system 앞에 고유 값을 붙여 이전 실행의 캐시가 없는 cold 상태에서 시작하고, 같은 세션에서 6턴을 돌린다. 각 단계의 첫 호출이 캐시를 쓰고(cache_write) 이후 호출이 읽는다(cache_read). 전체 입력 토큰 중 **36.8%가 캐시에서 읽혔다.**

| 단계 | 호출 | 입력 | 캐시 읽기 | 캐시 쓰기 | hit 비율 | 입력 비용 절감(추정) |
|---|---|---|---|---|---|---|
| 02 질의 재작성 | 6 | 3,379 | 7,360 | 1,472 | 0.603 | 51.2% |
| 03 의도 분류 | 6 | 485 | 5,815 | 1,163 | 0.779 | 66.2% |
| 04 도구 선택 | 12 | 26,807 | 16,258 | 1,478 | 0.365 | 32.0% |
| 05 근거 판정 | 6 | 18,665 | 5,090 | 1,018 | 0.205 | 17.5% |
| 06·07 답변 | 6 | 23,025 | 11,910 | 2,382 | 0.319 | 27.1% |

- system 비중이 큰 단계(분류·재작성)는 hit가 높고, 근거가 입력 대부분인 판정·답변 단계는 낮다. 절감 비율은 캐시 읽기 10%·쓰기 125% 가정으로 계산했다. 결과 파일: `eval/results/cache.csv`.
- 처음 측정한 45.3%는 직전 평가로 캐시가 이미 데워진 상태(cache_write 0)여서 기준이 불분명해 cold 재측정 값(36.8%)으로 교체했다. 서비스가 계속 쓰이는 warm 상태에서는 45% 안팎이다.

## 한계
- 청크는 대회 baseline(500자 Recursive)이라 표가 `<br>`·`|`로 깨져 있다. 화면에서는 정리해 보여준다.
- 조항 라벨(`clause`)은 청크 안 `제N조(제목)` 정규식 휴리스틱이라 비는 경우가 있다. 특약 구간(`section`)은 약관 목차 기준이라 정확하다.
- 고객 계약은 데모용 가상 데이터다. 상담 이력 요약·고객 안내 멘트는 구현하지 않았다.
- 토큰 스트리밍(선택)은 구현했다: JSON 구조화 출력에서 `answer` 값만 골라 SSE `token` 이벤트로 흘리고(`stream_json.py`, 무작위 분할 단위 테스트 `eval/test_stream_json.py`), 검증이 끝나면 최종 결과(인용·상태·근거)로 교체한다. 다만 답변 JSON에서 `condition_checks`(CoT)가 `answer`보다 앞이라 첫 글자는 답변 단계 후반에 나온다(예: 전체 11.1초 중 첫 글자 9.8초). 체감 이득은 글자가 흐르듯 나오는 표시와 마지막 1~2초 단축 정도다.
- 평균 지연은 약 10초(API 호출 6~7회). 판정·답변 단계가 길다.
