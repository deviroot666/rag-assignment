# 보험 약관 RAG: 검색 대회와 상담사용 멀티턴 챗봇

학원 AI 심화 과정 2주차 과제 제출용 저장소입니다. 같은 약관(ThePride 신한우리아이 치아보험 PlusⅢ 판매약관, 294쪽)으로 두 가지를 만들었습니다.

- **`contest/`** 약관 RAG 검색 대회. 질문 250개마다 근거 문단 Top-5를 찾습니다.
- **`chatbot/`** 보험 상담사용 멀티턴 RAG 챗봇. 약관 근거를 인용해 답하고, 근거가 없으면 답하지 않습니다.

## 바로 가기

- 대회 재현 절차와 구성: [1. 대회 재현](#1-대회-재현)
- 대회 결과와 점수 변화: [2. 대회 결과](#2-대회-결과)
- 챗봇 실행: [3. 챗봇 실행](#3-챗봇-실행)
- 폴더 구조: [4. 폴더 구조](#4-폴더-구조)
- 실행 환경: [5. 실행 환경](#5-실행-환경)
- 대회에서 쓴 모델·도구: [6. 사용한 모델·도구](#6-사용한-모델도구)
- 대회 한계와 주의: [7. 한계와 주의](#7-한계와-주의)

## 1. 대회 재현

### 최종 구성

1. 파싱: pymupdf4llm(쪽 단위, OCR 끔)
2. 청킹: 500자, 100자 겹침, 청크 772개(대회 baseline과 같음)
3. 후보: bge-m3 임베딩. 질문에서 특약 이름을 감지하면 그 특약의 쪽 범위를 먼저 놓음
4. 재순위: KURE-Reranker-nano가 청크 전체를 채점 → 상위 20개를 KURE-Reranker-base가 다시 채점. 입력 앞에 `[특약 > 관 > 조]` 위계 접두어
5. 배치 c: 두 모델 중 1·2위 점수 차이가 더 큰 모델의 1위를 1위로, 다른 모델의 1위를 2위로
6. 본문 구성: 중복 교체(70%), 500자 채움, 공백·ASCII 문장부호 제거, 안전망 칸, 두 모델의 1위가 갈린 문항은 두 후보를 250자씩 이어 붙임
7. LLM 근거 추출: Claude Haiku 5.5가 후보 본문에서 근거 문장을 인용 → 코드가 그 위치를 찾아 주변 250자와 기존 1위의 250자를 1위 칸에 넣음

### 점수 변화

| run | 바꾼 내용 | MRR@5 | Hit@1 | Hit@5 |
|---|---|---|---|---|
| baseline | 벡터 검색만 | 0.5321 | 0.440 | 0.680 |
| run99 | 재순위 2종 + 배치 c + 원문 500자 채움 (원문 그대로의 최고점) | 0.9571 | 0.932 | 0.992 |
| run106 | 공백·ASCII 문장부호 제거 본문 | 0.9705 | 0.952 | 0.996 |
| run113 | 5위 칸 안전망(특약 제한으로 빠진 후보, docling 텍스트) | 0.9713 | 0.952 | 1.000 |
| run123 | 안전망 칸을 2위로 (리더보드로 확인한 위치) | 0.9725 | 0.952 | 1.000 |
| run129 | 두 모델의 1위가 갈린 28문항에 두 후보를 250자씩 | 0.9745 | 0.956 | 1.000 |
| run132 | Haiku 5.5 근거 문장 추출(23문항 변경) | 0.9960 | 0.992 | 1.000 |
| run133 | Haiku 재호출 2회(5문항 변경) | 0.9980 | 0.996 | 1.000 |

각 변경은 문항 번호가 아니라 규칙으로 대상을 고릅니다(예: "두 모델의 1위가 다른 문항", "인용 위치가 1위 칸 밖인 문항"). 코드에 문항별 정답은 없습니다.

run별 전체 기록(실패한 실험 포함)은 [`contest/runs.md`](contest/runs.md), 요약은 [`contest/PRESENTATION_SUMMARY.md`](contest/PRESENTATION_SUMMARY.md)에 있습니다.

### 재현 절차

`contest` 폴더에서 실행합니다. run별 명령은 `contest/runs/<run>/config.json`에 있습니다.

| 단계 | 명령 |
|---|---|
| 자료 받기와 청킹 | `python baseline.py` |
| 후보 300개와 nano 재순위 | `python eval/contest_rerank.py --run run54` (환경 변수는 파일 맨 위 설명 참고) |
| nano 전체 청크 재순위 | `python -m eval.full_rerank score --run run68` |
| 원문 500자 본문(run99) | `python -m eval.v3_len --base run75 --run run99` |
| 가공 본문(run106) | `python -m eval.v3_r75 --body np --run run106` |
| docling 파싱 | `python -m eval.docling_cmp parse` |
| 안전망 칸(run113, run123) | `python -m eval.v3_r113 --run run113`, `python -m eval.v3_r123 --run run123` |
| 두 후보 반씩(run129) | `python -m eval.v3_half stage2 --layout run129 --run run129` |
| Haiku 근거 추출(run132) | `python -m eval.v3_quote eval --make e3b --run run132` |
| Haiku 재호출 반영(run133) | `python -m eval.v3_quote2 eval --run run133` |

재현할 때 알아둘 점입니다.

- **이 저장소만으로는 최종 제출 파일을 다시 만들 수 없습니다.** 대회 질문, 약관 PDF, Haiku 응답 기록, 중간 점수 파일이 저장소에 없습니다.
- **Haiku 단계는 저장한 응답으로 재현합니다.** Haiku 5.5의 API는 temperature 지정을 받지 않아, 새로 호출하면 일부 문항의 답이 달라집니다. 응답 전문은 `contest/runs/quote/`에 저장해 두었고(저장소에는 없음), 위 두 명령은 저장분을 읽습니다. 재현할 때는 `ask` 명령으로 새로 호출하지 않습니다.
- 처음부터 끝까지 다시 돌려 검증한 적은 없습니다. 확인한 것은 마지막 단계입니다. run132와 run133을 만들 때 "코드로 다시 만든 직전 구성이 직전 제출 파일과 250문항 모두 같다"는 검사를 통과했습니다.
- 마지막 단계 스크립트는 자체 평가셋(synth) 평가를 함께 돌리므로 synth 쪽 점수 파일도 필요합니다.
- 위계 접두어 파일(`eval/chunks_meta.json`)을 다시 만드는 명령은 `eval/pages_text.json`을 읽는데, 이 파일은 지금 남아 있지 않습니다. `eval/dump_pages.py`로 먼저 만들어야 합니다(이번에 다시 돌려 확인하지는 않았습니다).

## 2. 대회 결과

| 구분 | MRR@5 | Hit@1 | Hit@5 |
|---|---|---|---|
| 대회 baseline (벡터 검색 Top-5) | 0.5321 | 0.440 | 0.680 |
| 원문 그대로 본문의 최고점 (run99) | 0.9571 | 0.932 | 0.992 |
| **최종 제출 (run133)** | **0.9980** | **0.996** | **1.000** |

최종 제출(run133)은 아래 조건에서 나온 점수입니다.

- passage가 원문 그대로가 아닙니다. 공백과 ASCII 문장부호를 지운 가공 본문입니다.
- 일부 칸은 서로 다른 구간을 이어 붙인 passage입니다.
- Claude Haiku 5.5(유료 API)의 근거 문장 추출을 썼습니다.
- 안전망 칸의 규칙과 위치는 리더보드 점수를 보고 채택했습니다.

위 네 가지를 쓰지 않은 구성의 최고점은 run99의 0.9571입니다.

챗봇 평가(정성 평가, 실행마다 1~2턴의 차이가 있음): 개발 시나리오 24턴 0.917, 홀드아웃 12턴 0.833. 기록은 [`chatbot/eval/results/history.csv`](chatbot/eval/results/history.csv)에 있습니다.

## 3. 챗봇 실행

자세한 내용은 [`chatbot/README.md`](chatbot/README.md)에 있습니다.

```
cd chatbot
python -m uvicorn app:app --port 8100
```

브라우저에서 http://localhost:8100 을 열고, 데모 고객을 고른 뒤 질문합니다. 약관 청크 파일(`chatbot/data/chunks.json`)은 약관 파생 데이터라 저장소에 없습니다. 대회 baseline으로 청크를 먼저 만들어야 합니다.

코드로 확인한 구현 내용은 다음과 같습니다.

- **멀티턴**: 세션마다 대화 상태(상품, 특약, 사고, 일자, 주제)와 대화 이력을 서버에 둡니다. 모델에는 최근 3턴을 보냅니다(`pipeline.py`).
- **질의 재작성**: 후속 질문을 앞선 대화로 채워 검색용 독립 질문으로 바꿉니다(`pipeline.rewrite`).
- **한 턴 8단계**: 입력 → 재작성 → 의도 분류 → 검색(Function calling) → 근거 판정 → 답변 → 구조화 출력 → 화면.
- **인용 검증**: 답변의 인용문이 근거 원문에 실제로 있는지 코드로 확인합니다.
- **평가 시나리오**: 개발용 8개와 홀드아웃 4개, 모두 3턴짜리입니다.

챗봇의 검색기는 대회 초기 구성(run02 방식: e5-small 벡터 Top-30 → bge-reranker-v2-m3 재순위)입니다. 대회 최종 구성(run133)의 본문 가공, 이어 붙인 칸, Haiku 근거 추출, 리더보드로 확인한 규칙은 챗봇에 들어 있지 않습니다. 챗봇은 `contest/` 코드를 import하지 않습니다.

## 4. 폴더 구조

| 폴더·파일 | 무엇인가 | 시작 파일 | 자세한 문서 |
|---|---|---|---|
| `contest/` | 대회 실험 코드와 기록 | `contest/baseline.py`, `contest/eval/` | [`contest/runs.md`](contest/runs.md), [`contest/PRESENTATION_SUMMARY.md`](contest/PRESENTATION_SUMMARY.md) |
| `contest/eval/` | 실험 스크립트(파일 하나가 실험 하나), 자체 평가셋 | `python -m eval.<이름>` | 각 파일 맨 위 설명 |
| `contest/runs/` | run별 `config.json`(바꾼 내용과 재현 명령) | – | `contest/runs.md` |
| `chatbot/` | 멀티턴 RAG 챗봇(FastAPI) | `chatbot/app.py` | [`chatbot/README.md`](chatbot/README.md) |
| `requirements.txt` | 실습용 가상환경 패키지 목록 | – | – |
| `contest/requirements.txt` | 대회 baseline용 패키지 목록(CPU) | – | [`contest/baseline/rag_baseline/README.md`](contest/baseline/rag_baseline/README.md) |

저장소에 올리지 않은 것: 대회 질문과 제출 파일, 약관 PDF와 그 파생 데이터(청크, 임베딩, 파싱 결과), LLM 호출 기록, 점수 캐시, 내려받은 모델, 가상환경. 대회 규칙이 평가셋의 외부 공유를 금지하기 때문입니다.

## 5. 실행 환경

- Windows 11, Python 3.14.10에서 작업했습니다. 다른 버전에서는 돌려 보지 않았습니다.
- 가상환경 만들기와 설치:

```
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
```

- API 키는 `.env` 파일의 `CLAUDE_API_KEY`에 넣습니다. `.env`는 저장소에 올리지 않습니다.
- GPU가 필요한 작업: 대회의 재순위(KURE-Reranker-nano, KURE-Reranker-base). RTX 3050 6GB에서 작업했습니다. 대회용 GPU 가상환경(`contest/.venv-gpu`)은 패키지 목록 파일을 따로 두지 않았고, 핵심 버전은 6절 표에 적었습니다.
- GPU가 필요 없는 작업: 대회 baseline, 본문 구성 단계, 챗봇(GPU가 있으면 재순위를 GPU로 실행).

## 6. 사용한 모델·도구

최종 제출(run133)에 쓴 것:

| 종류 | 이름 | 버전 |
|---|---|---|
| 파싱 | pymupdf4llm | 2.1 |
| 파싱(안전망 칸 일부) | docling (CPU, OCR 끔, 표 구조 켬) | 2.154.0 |
| 청킹 | langchain-text-splitters RecursiveCharacterTextSplitter | 1.1.3 |
| 임베딩 | BAAI/bge-m3 | – |
| 재순위 | nlpai-lab/KURE-Reranker-nano, nlpai-lab/KURE-Reranker-base | – |
| LLM | Claude Haiku 5.5 (`claude-haiku-5-5`, 근거 문장 추출) | – |
| 실행 | sentence-transformers 6.3.0, transformers 5.23.0, torch 2.14.1+cu130, anthropic 2.15.0 | – |

실험에만 쓰고 최종 제출에는 쓰지 않은 것:

| 종류 | 이름 | 비고 |
|---|---|---|
| 임베딩 | intfloat/multilingual-e5-small | baseline, 챗봇 검색기 |
| 재순위 | BAAI/bge-reranker-v2-m3, dragonkue/bge-reranker-v2-m3-ko, mmarco-mMiniLMv2, Qwen3-Reranker-0.6B·4B, gte-multilingual-reranker-base | bge-reranker-v2-m3는 초기 재순위 모델이었고 KURE로 교체. 나머지는 자체 평가에서 KURE보다 낮거나 기준 미달로 기각. bge-reranker-v2-m3는 챗봇 검색기에 사용 |
| LLM | Claude Sonnet 5.5 | 재순위 실험(run34, run37). 자체 평가셋에만 호출, 미제출 |
| LLM | Claude Opus 5.5 | 재순위 스크립트(`eval/opus_rerank.py`)만 있고 `runs.md`에 실행 결과 기록 없음 |
| LLM | Claude Haiku 5.5 | 자체 평가셋(synth) 생성, 재순위·질의 재작성 실험 |

챗봇의 LLM 호출은 모두 Claude Haiku 5.5입니다.

## 7. 한계와 주의

- **자체 평가셋(synth)의 한계.** LLM으로 만든 242문항입니다. 본문 구성 변경의 방향은 맞혔지만, 순위 규칙 변경은 리더보드 결과를 아는 세 번 중 두 번 방향이 틀렸습니다.
- **리더보드로 확인한 규칙이 있습니다.** 안전망 칸의 채택과 위치(run113, run123)는 자체 평가가 아니라 제출 점수를 보고 정했습니다. 총 제출은 41회입니다.
- **원문 그대로가 아닙니다.** 대회 안내는 "원문 텍스트를 그대로 넣는다"고 되어 있습니다. run103 이후의 본문은 공백과 문장부호를 지웠고, run125 이후에는 구간을 이어 붙인 칸이 있습니다.
- **유료 API 비용.** Haiku 근거 추출에 1.783달러를 썼습니다(run132 0.491, run133 0.730, 추가 재호출 0.369, 2위 칸 확인 0.193). 그 밖에 기록이 남은 것은 Haiku 재순위 실험 약 0.22달러, 질의 재작성 약 0.0145달러입니다. Sonnet 실험과 평가셋 생성 비용은 기록에서 확인하지 못했습니다.
- **챗봇 평가는 표본이 작습니다.** 개발 24턴, 홀드아웃 12턴이고 실행마다 1~2턴이 달라집니다.
