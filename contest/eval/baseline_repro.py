"""Q1: 대회가 준 baseline.py의 파싱·분할 설정을 그대로 써서 청크 목록을 다시 만든다(수정 없음). pymupdf4llm이 있는 .venv로 실행.
baseline.py의 parse_pdf(), chunk_pages()를 그대로 불러 쓴다: pymupdf4llm.to_markdown(page_chunks=True, use_ocr=False) → RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100, 기본 구분자).
결과: eval/chunks_baseline_repro.json (policy.pdf 파생물, git 제외). 우리 청크(eval/chunks_baseline.json)와 비교한다.
실행: .venv/Scripts/python.exe eval/baseline_repro.py
"""
import hashlib
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.stdout.reconfigure(encoding="utf-8")


def main():
    spec = importlib.util.spec_from_file_location("baseline", str(CONTEST / "baseline" / "rag_baseline" / "baseline.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.PDF = str(CONTEST / "policy.pdf")  # 같은 policy.pdf를 가리키게만 한다(설정은 baseline.py 그대로)
    import langchain_text_splitters
    import pymupdf4llm
    print("pymupdf4llm", getattr(pymupdf4llm, "__version__", "?"), "| langchain-text-splitters", getattr(langchain_text_splitters, "__version__", "?"),
          "| CHUNK_SIZE", b.CHUNK_SIZE, "| CHUNK_OVERLAP", b.CHUNK_OVERLAP, flush=True)
    print("policy.pdf sha1", hashlib.sha1(open(b.PDF, "rb").read()).hexdigest()[:12], flush=True)
    chunks = b.chunk_pages(b.parse_pdf())
    (HERE / "chunks_baseline_repro.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    ours = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda c: c["id"])
    print(f"재현 청크 {len(chunks)}개, 평균 {statistics.mean(len(c['text']) for c in chunks):.0f}자, 최대 {max(len(c['text']) for c in chunks)}자"
          f" | 우리 청크 {len(ours)}개, 평균 {statistics.mean(len(c['text']) for c in ours):.0f}자")
    same = sum(a["text"] == c["text"] and a["page"] == c["page"] and a["id"] == c["id"] for a, c in zip(chunks, ours))
    both = len({(c["page"], c["text"]) for c in chunks} & {(c["page"], c["text"]) for c in ours})
    print(f"id·쪽·본문이 모두 같은 청크 {same}/{len(ours)} | (쪽, 본문) 집합이 겹치는 청크 {both}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
