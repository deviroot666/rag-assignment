# 약관 RAG 검색 대회 Baseline

대회 사이트: https://rag-contest.asmr-cove.workers.dev

가장 기본 구성으로 약관 PDF에서 질문별 근거 passage Top-5를 찾아 제출 파일(`submission.json`)을 만든다.

```
PDF 받기 → 파싱(pymupdf4llm, OCR 끔) → 청킹(500자, 100자 겹침)
→ 임베딩(multilingual-e5-small, CPU) → Chroma(코사인) → 질문별 Vector Top-5 → submission.json
```

## 테스트 환경

| 항목 | 값 |
|---|---|
| OS | Windows 11 |
| Python | 3.11.0 (가상환경 `C:\rag\.venv`) |
| 장치 | CPU만 사용 (GPU 불필요) |
| 패키지 버전 | `requirements.txt` 참고 |

## 설치

```powershell
cd C:\rag
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r contest\requirements.txt
```

`requirements.txt`는 CPU 전용 torch 인덱스를 함께 지정한다. 처음 실행할 때 임베딩 모델(약 470MB)을 Hugging Face에서 내려받는다.

## 실행

```powershell
C:\rag\.venv\Scripts\python.exe C:\rag\contest\baseline.py
```

- `policy.pdf`, `submission_template.json`이 폴더에 없으면 대회 사이트에서 자동으로 내려받는다.
- 테스트 결과: 294쪽 → 청크 772개, 질문 250개, 형식 검사 통과, 약 2분 30초 (모델 다운로드 제외).

## 산출물 (모두 `C:\rag\contest`)

| 파일 | 설명 |
|---|---|
| `submission.json` | 리더보드 제출 파일 (질문마다 contexts에 passage 원문 최대 5개) |
| `submit_check.html` | 질문별 Top-5와 쪽 번호를 보는 제출 전 점검 페이지 |
| `chroma_db/` | 벡터 DB |

## 제출

1. 대회 사이트에 이름(팀명)을 입력해 접속한다.
2. **제출** 버튼으로 `submission.json`을 업로드한다.
3. **제출 기록**에서 채점 결과를 확인한다 (보통 1~4분, 이름당 하루 5회).

## 제출 규칙 요약

- 질문당 passage 최대 5개, passage 하나 최대 500자, 파일 3MB 이하
- 주 지표 MRR@5, 보조 지표 Hit@1 · Hit@5
- passage가 정답 근거 글자(2-gram)의 70% 이상을 담으면 정답
- 특약을 지정한 질문은 그 특약의 조항만 정답

## Baseline 점수

| MRR@5 | Hit@1 | Hit@5 |
|---|---|---|
| 0.5321 | 0.44 | 0.68 |

## 설정 바꾸기

`baseline.py` 위쪽 상수를 고친다.

| 상수 | 기본값 | 설명 |
|---|---|---|
| `CHUNK_SIZE` | 500 | 청크 길이 (대회 상한 500자) |
| `CHUNK_OVERLAP` | 100 | 청크 겹침 |
| `EMBED_MODEL` | intfloat/multilingual-e5-small | 임베딩 모델 |
| `TOP_K` | 5 | 질문당 제출 passage 수 (최대 5) |

개선은 한 번에 하나씩 바꿔 제출하고, 바꾼 내용과 점수를 Run 기록에 남긴다.
