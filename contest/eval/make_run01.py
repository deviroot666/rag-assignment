"""run01 산출물 정리: 제출 형식 검사 + runs/run01/{submission.json, config.json}"""
import json
import shutil
from pathlib import Path

CONTEST = Path(__file__).resolve().parent.parent
SRC = CONTEST / "baseline" / "rag_baseline" / "submission.json"
OUT = CONTEST / "runs" / "run01"


def check_format(path: Path):
    errors = []
    raw = path.read_bytes()
    if len(raw) > 3 * 1024 * 1024:
        errors.append(f"파일 크기 {len(raw):,}B > 3MB")
    res = json.loads(raw.decode("utf-8"))["results"]
    ids = [r["id"] for r in res]
    if len(set(ids)) != len(ids):
        errors.append("id 중복")
    if sorted(ids) != [f"q{i:03d}" for i in range(1, 251)]:
        errors.append("id가 q001~q250이 아님")
    for r in res:
        if len(r["contexts"]) != 5:
            errors.append(f"{r['id']}: contexts {len(r['contexts'])}개")
        if any(len(c) > 500 for c in r["contexts"]):
            errors.append(f"{r['id']}: 500자 초과")
    return errors, len(raw)


if __name__ == "__main__":
    errs, size = check_format(SRC)
    print("형식 검사:", "통과" if not errs else errs[:10], f"({size / 1024:.0f}KB)")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC, OUT / "submission.json")
    config = {
        "run": "run01",
        "parser": "pymupdf4llm 2.1 (page_chunks=True, use_ocr=False)",
        "chunking": {"splitter": "RecursiveCharacterTextSplitter", "chunk_size": 500, "chunk_overlap": 100},
        "embedding": "intfloat/multilingual-e5-small (CPU, normalize, 문서 'passage: ' / 질문 'query: ')",
        "vector_store": "Chroma (cosine)",
        "k": 5,
        "seed": 42,
        "seed_note": "baseline은 랜덤 요소가 없음(임베딩·코사인 검색 결정적). 자체 평가셋 추출·검색기에는 seed 42 고정",
        "python": "3.11.9",
        "requirements": "requirements.txt (pip freeze)",
        "source": "rag_baseline.zip 원본 baseline.py 무수정 실행",
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장:", OUT)
