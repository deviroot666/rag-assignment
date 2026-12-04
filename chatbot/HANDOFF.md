# 챗봇 작업 인수인계 (2026-12-02 기준)

## 과제
2주차 추가 과제: **보험 상담사용 멀티턴 RAG 챗봇**. 원문은 `C:\Users\hi\Downloads\2주차 RAG와 검색평가 강의자료.pdf` 64~71쪽.
- 필수: 대회 검색 시스템을 도구로 연동 / 3턴 이상 멀티턴 / 모든 답변에 조항·쪽 인용 / 근거 없으면 보류·되묻기 / 1주차 기법 최대한 활용
- 제출물: 동작하는 웹 서비스, 정성 평가 결과와 개선 히스토리(엑셀 또는 아티팩트), 문서화(실행법·구조·모델·프롬프트)
- 선택: 스트리밍, 근거 하이라이트, 상담 이력 요약, 고객 안내 멘트, Prefix cache 측정

## 규칙
- Claude 호출은 `claude-haiku-5-5`만 쓴다 (`rag/CLAUDE.md`). API 키는 `rag/.env`의 `CLAUDE_API_KEY`.
- 대회(`rag/contest`)는 다른 창에서 진행 중이다. 이 폴더(`rag/chatbot`)만 수정하고, 대회 파일은 읽기 전용으로만 쓴다.
- 대회 run이 도는 동안은 GPU를 같이 쓰므로 이 작업을 돌리지 않는다 (사용자 요청). 재개는 대회 run 완료 후.
- 산출 파일은 한국어. 콘솔 한글이 깨지면 `PYTHONIOENCODING=utf-8`.
- 약관 파생 데이터(`data/chunks.json`, `data/chunk_emb.npy`)와 로그는 git에 올리지 않는다 (`.gitignore` 처리됨).

## 실행 환경
- Python: `rag/contest/.venv-gpu` (torch cu130, GPU 사용 가능). 여기에 fastapi·anthropic·openpyxl을 추가 설치했다.
- 서버: `cd rag/chatbot` → `..\contest\.venv-gpu\Scripts\python.exe -m uvicorn app:app --port 8100` → http://localhost:8100 (모델 로드에 약 50초)
- 터미널 점검: `python cli_test.py C001`
- 평가: `python eval/run_eval.py --note "변경 내용"` (`--only S1,S3`, `--no-save`). 24턴 전체는 약 6~8분. 쉘에서 `&`로 돌리면 래퍼가 먼저 끝났다고 알림이 오니 로그 파일(`data/eval_*.log`)의 `저장:` 줄을 기다릴 것.
- 주의: 이 환경에서 Bash heredoc의 백슬래시가 절반으로 줄어든다. 정규식·`\n`이 들어간 코드는 Edit 도구나 백슬래시 없는 코드로 쓸 것.

## 구조 (`rag/chatbot/`)
| 파일 | 역할 |
|---|---|
| `retriever.py` | 대회 run02 방식: e5-small 벡터 Top-30 → bge-reranker-v2-m3 재순위(GPU fp16, 약 1초). 청크는 `data/chunks.json`(대회 baseline 청크 772개 복사본). 쪽 구간→특약 이름(`SECTIONS`, 약관 목차 기준), 특약 필터 지원 |
| `tools.py` | 도구 실행부: `search_policy(query,k,section)`, `get_clause(page)`, `get_contract()`. 데모 고객 계약은 `data/contracts.json`(C001 김민수, C002 이서연) |
| `prompts.py` | 단계별 system 프롬프트·JSON 스키마·Markdown user 빌더. 고정 system은 앞에, 바뀌는 값은 user 구역에만 |
| `llm.py` | Haiku 5.5 호출 래퍼. 구조화 출력(`output_config` json_schema), `thinking` 끔, system에 cache_control, 단계별 지연·토큰 trace |
| `pipeline.py` | 한 턴 처리: 02 질의 재작성 → 03 의도 분류(검색과 병렬) → 04 약관 검색(Function calling, 도구 호출 4회 상한) → 05 근거 판정 0·1·2 → 06·07 답변+구조화 출력 → 인용 검증·상태 갱신 |
| `app.py` | FastAPI: `/api/customers`, `/api/start`, `/api/chat`(SSE로 단계 진행·결과), 로그 `data/logs/turns.jsonl` |
| `static/chat.html` | 웹 화면: 고객 선택, 대화, 상태 칩, 인용 버튼, 근거 패널(인용문 하이라이트), 처리 과정(단계별 시간·토큰·캐시) |
| `eval/scenarios.json`, `eval/run_eval.py` | 멀티턴 시나리오 8개(24턴), 규칙 채점+Haiku 루브릭 채점, 결과를 `eval/results/history.csv`·`detail.csv`·`history.xlsx`에 누적 |

동작 규칙: 근거 판정 0점이면 답변 보류/되묻기, 인용 없는 답변은 내보내지 않음(withheld), 약관 밖 질문은 거절. 쪽·조항은 코드가 근거에서 채우고 인용문 일치 여부를 검증한다.

## 평가 기록 (`eval/results/history.csv`)
| run | 종합 통과율 | 근거 충실도 | 완결성 | 평균 지연 | 변경 |
|---|---|---|---|---|---|
| v1 | 0.708 | 1.24 | 1.47 | 11.0s | 기준선 (계약 정보 주입, 의도·검색 병렬) |
| v2 | 0.833 | 1.53 | 1.63 | 16.5s | 특약 구간 라벨·특약 필터, 의도·재작성·되묻기 규칙 보정, 채점기에 계약 정보 제공, 정답 쪽 확장 |
| v3 | (미저장) | | | | 코드는 반영됨. 평가 도중 중단 |

v3에서 코드에 반영한 것: 재작성에서 고객 계약의 특약을 임의로 덧붙이지 않기, 답변 문장은 인용한 근거로만 쓰기, 인용문은 원문 그대로 15~40자 복사, 인용 검증을 2-gram 85% 일치까지 허용(`_quote_match`), state_update의 rider는 상담사가 말했을 때만, 정답 쪽 보정(S4-1에 48·96, S5-3에 44·79 추가).

## 남은 일
1. v3 평가 재실행 (`--note "v3 ..."`) 후 v2와 비교. 남은 약점 후보: S3-2/3(임플란트 후속 질문이 특정임플란트치조골이식술특약으로 샘), S4-1(인용하지 않은 근거 사용), 인용문 검증률 0.77
2. 지연 줄이기 (평균 11~16초). 판정·답변 단계가 길다. 필요하면 condition_checks 단축, 답변 토큰 제한
3. Prefix cache 측정: 현재 일부 단계에서 cache_read가 보이지만 답변 단계는 0. 고정 system 길이와 hit 비율을 기록해 문서에 넣기
4. 선택 기법: 스트리밍(현재는 단계 진행만 SSE), 상담 이력 요약, 고객 안내 멘트
5. 제출용 정리: README(실행 방법·구조·사용 모델·프롬프트 위치), 개선 히스토리 엑셀 정리(`history.xlsx`) 또는 아티팩트
6. 1주차 기법 체크리스트 대조 (System/User 분리, Markdown 템플릿, Few-shot, Chaining, CoT, Rubric, 정보 부족 처리, Structured Outputs, Function calling, Context Engineering, Prefix cache, 평가·개선)

## 알려진 한계
- 청크는 대회 baseline(500자 Recursive)이라 표가 `<br>`·`|`로 깨져 있다. 대회에서 더 좋은 청킹·검색(run99/run132 계열)이 나왔으면 `retriever.py`에 옮기는 것을 검토.
- 조항 라벨(`clause`)은 청크 안 `제N조(제목)`을 정규식으로 잡는 휴리스틱이라 비어 있는 경우가 있다. 특약 구간(`section`)은 목차 기준이라 정확하다.
- 계약 정보는 데모용 가상 데이터다.
