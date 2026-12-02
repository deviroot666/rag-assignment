"""policy.pdf를 baseline과 같은 방식(pymupdf4llm, 쪽 단위, OCR 끔)으로 파싱해 eval/pages_text.json에 저장한다.
조항 단위 청킹 실험의 입력이다. policy.pdf 파생물이라 git에서 제외한다.
"""
import json
import sys
from pathlib import Path

import pymupdf4llm

CONTEST = Path(__file__).resolve().parent.parent
PDF = CONTEST / "baseline" / "rag_baseline" / "policy.pdf"
OUT = Path(__file__).resolve().parent / "pages_text.json"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pages = pymupdf4llm.to_markdown(str(PDF), page_chunks=True, use_ocr=False)
    rows = [{"page": i + 1, "text": p["text"]} for i, p in enumerate(pages)]
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("쪽 수:", len(rows))
