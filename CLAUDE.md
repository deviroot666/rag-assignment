# CLAUDE.md

## LLM API 사용 규칙

- 개발 중 호출하는 모든 Claude API는 **Haiku 5.5**(`claude-haiku-5-5`)만 사용한다.
- 다른 모델(Sonnet, Opus 등)은 코드, 테스트, 예제 어디에서도 사용하지 않는다.
- 모델 ID는 코드에 `claude-haiku-5-5`로 명시한다.

## 언어 규칙

- 사용자가 Claude에게 주는 명령은 영어일 수 있다 (입력 토큰 절약용).
- 프로젝트에서 만드는 파일(코드, 주석, 문서, 프롬프트 파일 등)은 한국어로 작성한다.

## 개발 환경

- Python 가상환경은 프로젝트 루트의 `venv`를 사용한다. (cmd: `venv\Scripts\activate.bat`)
- API 키는 이 폴더(`fde`)의 `.env`에서 `CLAUDE_API_KEY`로 읽는다. 상위 폴더나 `fwork`의 `.env`와는 별개로 관리하며 공유하지 않는다.
- 콘솔 한글이 깨지면 `PYTHONIOENCODING=utf-8`을 설정한다.

## IT 헬프데스크 챗봇 (itbot/)

- 실행: `venv\Scripts\activate.bat` 후 `cd itbot`, `uvicorn app:app --port 8000` 실행, 브라우저에서 `http://127.0.0.1:8000` 접속.
- 로그인은 사용자 ID만 입력한다. 데모 ID는 1(김민수), 2(이서연)이고, 각자 본인 자산 DB(`data/users/<id>/assets.json`)만 조회된다.
- 프롬프트 캐싱: `prompts.py`의 SYSTEM_PROMPT와 TOOLS는 모든 호출에서 동일하게 유지한다. 사용자나 턴마다 바뀌는 값은 `build_user_content()`(동적 suffix)에만 넣는다.
- 호출 흐름: ANALYZE(분류+추출) → REPLY(function calling, 토큰 스트리밍) → SCORE(응답 후 실행).
- 요청 로그는 `data/logs/user_<id>.jsonl`에 request_id별로 쌓이고 git에서 제외된다.

## 평가 스크립트 (eval/)

- 분류 평가: `venv\Scripts\python.exe eval\eval_cls.py --note "변경사항"` (난제만: `--only-featured`, 호출 없이 확인: `--dry-run`, 기록 없이: `--no-save`).
- 프로덕션과 동일한 `pipeline.run_stage("ANALYZE", ...)`를 호출하므로 프롬프트를 바꾸면 결과가 바로 달라진다. 모델은 Haiku 5.5만 쓴다.
- 결과는 `eval/results/`에 누적된다: `cls_history.csv`(실행당 1행), `cls_detail.csv`(항목별), `cls_confusion_<run_id>.csv`(혼동 행렬).
- `--note`는 필수다 (대화형이면 입력을 묻고, 아니면 실행을 막는다). `--note ""`는 "(미입력)"으로 기록된다.
- 핵심 지표는 accuracy(strict, lenient)와 F1(macro, 라벨별)이다.
- 단독 스크립트 비교: `--variant llm_cls` 또는 `llm_cls_v2`는 해당 파일의 시스템 프롬프트로 평가한다 (문의 한 줄만 입력하므로 `--type single` 사용). 기본값 `analyze`는 프로덕션 ANALYZE.
- 추출 평가: `venv\Scripts\python.exe eval\eval_extract.py --note "변경사항"` (변형 비교: `--variant llm_extract_v2` 또는 `llm_extract`는 `--type single` 사용, 호출 없이 확인: `--dry-run`). 데이터는 `eval/extract_eval.json`, `--note`는 필수.
- 결과는 `eval/results/ext_history.csv`(실행당 1행), `ext_detail.csv`(항목별)에 누적된다. 정확도(exact, 필드별 accuracy/F1)와 함께 속도(평균, p50, p95, 최대 지연)와 비용(총, 항목당, 1,000건당, 정답 1건당)을 기록한다.
- 비용은 `eval/pricing.py`의 단가표(Haiku 5.5, 출처 https://platform.claude.com/docs/en/about-claude/pricing, 2026-11-21 확인)로 요청마다 계산한다. 평가 보조 호출(llm_extract의 JSON 변환)은 지연, 비용에서 빼고 `eval_overhead_cost_usd`에 따로 기록한다. 분류 평가 history에도 `total_cost_usd` 등이 추가됐다.
- 채점 평가: `venv\Scripts\python.exe eval\eval_scoring.py --note "변경사항"` (호출 없이 확인: `--dry-run`, 기록 없이: `--no-save`). 데이터는 `eval/scoring_eval.json`(50개, 5지표 정답 점수와 근거), `--note`는 필수.
- 기본 `--variant score`는 프로덕션 `run_stage("SCORE", ...)`이고, 정답 분류와 추출로 analysis를 만들어 SCORE만 격리해서 평가한다. `--analysis pipeline`이면 ANALYZE를 먼저 호출한다(호출 2회). 비교용 `--variant llm_scoring_v2`(3단계, 호출 3회)와 `llm_scoring`(0~2점 단순 프롬프트, level3 지표만)이 있다.
- 핵심 지표는 `total_mae`, `total_within1`, `spearman`, `level3_acc`, `level3_macro_f1`이다. 총점은 모델이 쓴 값이 아니라 5개 지표 합으로 채점하고, 불일치는 `total_mismatch`로 따로 센다. 파싱 실패는 오답이다.
- 결과는 `eval/results/score_history.csv`(실행당 1행), `score_detail.csv`(항목별), `score_confusion_<run_id>.csv`(level3와 지표별 혼동 행렬)에 누적된다. 속도와 비용 컬럼은 추출 평가와 같다.
- 정답은 prompts.py SCORE 절 루브릭 문장으로만 판정했다(분류별로 엄격하게 보는 지표 규칙은 반영하지 않음). 판정 기준은 `scoring_eval.json`의 `meta.guideline`, 경계 사례는 `boundary` 태그와 `notes`를 본다.
- 홀드아웃 정책: 프롬프트 튜닝은 개발셋만 보고 한다. 분류 홀드아웃은 `eval/cls_holdout.json`(30개), 스코어링 홀드아웃은 `scoring_eval.json`의 `split: holdout` 15개(`eval_scoring.py --split holdout`, 기본은 dev만 평가)다. 홀드아웃의 오답을 보고 프롬프트를 고치지 않고, 최종 확인 때만 평가한다.
