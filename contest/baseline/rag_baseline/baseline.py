"""
약관 RAG 검색 대회 Baseline (가장 기본 구성)
  PDF 받기 → 파싱 → 청킹 → 임베딩·Chroma 저장 → 질문별 Vector Top-5 → submission.json

실행:  C:\\rag\\.venv\\Scripts\\python.exe C:\\rag\\contest\\baseline.py
필요 패키지:  pip install pymupdf4llm langchain-text-splitters chromadb sentence-transformers
산출물 (이 파일과 같은 폴더):
  policy.pdf, submission_template.json   대회 자료 (없으면 사이트에서 내려받음)
  chroma_db/                             벡터 DB
  submission.json                        리더보드 제출 파일
  submit_check.html                      제출 전 점검 페이지
"""
import html
import json
import os
import sys
import time
import urllib.request

import chromadb
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")

# ── 설정 ──────────────────────────────────────────────
SITE = "https://rag-contest.asmr-cove.workers.dev"
DIR = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(DIR, "policy.pdf")
TEMPLATE = os.path.join(DIR, "submission_template.json")
DB_DIR = os.path.join(DIR, "chroma_db")
OUT = os.path.join(DIR, "submission.json")
CHECK_HTML = os.path.join(DIR, "submit_check.html")

CHUNK_SIZE = 500        # 대회 규칙: passage 최대 500자
CHUNK_OVERLAP = 100
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5               # 대회 규칙: 질문당 최대 5개
MAX_PASSAGE = 500
MAX_FILE_BYTES = 3_000_000


def download_if_missing():
    """0. 대회 자료 받기"""
    for name, path in [("policy.pdf", PDF), ("submission_template.json", TEMPLATE)]:
        if not os.path.exists(path):
            print(f"[0] 내려받는 중: {name}")
            req = urllib.request.Request(f"{SITE}/files/{name}", headers={"User-Agent": "rag-baseline"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as f:
                f.write(r.read())


def parse_pdf():
    """1. 파싱: pymupdf4llm, 쪽 단위, OCR 끔"""
    pages = pymupdf4llm.to_markdown(PDF, page_chunks=True, use_ocr=False)
    print(f"[1] 파싱: {len(pages)}쪽")
    return [p["text"] for p in pages]


def chunk_pages(pages):
    """2. 청킹: RecursiveCharacterTextSplitter 500자, 100자 겹침 (쪽 번호 메타데이터 유지)"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for page_no, text in enumerate(pages, 1):
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append({"id": f"c{len(chunks):05d}", "page": page_no, "text": piece})
    print(f"[2] 청킹: {len(chunks)}개")
    return chunks


def build_db(chunks, model):
    """3. 임베딩 → Chroma (코사인). e5는 문서에 'passage: ' 접두어"""
    client = chromadb.PersistentClient(DB_DIR)
    try:
        client.delete_collection("contest")
    except Exception:
        pass
    col = client.create_collection("contest", metadata={"hnsw:space": "cosine"})
    emb = model.encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True,
                       batch_size=32, show_progress_bar=True).tolist()
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            embeddings=emb, metadatas=[{"page": c["page"]} for c in chunks])
    print(f"[3] DB 저장: {DB_DIR}")
    return col


def search_all(col, model, questions):
    """4. 질문별 Vector Top-5. e5는 질문에 'query: ' 접두어"""
    q_emb = model.encode(["query: " + q["question"] for q in questions], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=TOP_K)
    out = []
    for q, docs, metas in zip(questions, res["documents"], res["metadatas"]):
        out.append({"id": q["id"], "question": q["question"],
                    "contexts": [d[:MAX_PASSAGE] for d in docs],
                    "pages": [m["page"] for m in metas]})
    print(f"[4] 검색: 질문 {len(out)}개")
    return out


def check_format(results, n_expected):
    """5. 제출 전 형식 검사 (사이트 규칙과 동일)"""
    errors = []
    ids = [r["id"] for r in results]
    if sorted(ids) != [f"q{i:03d}" for i in range(1, n_expected + 1)]:
        errors.append("id 누락 또는 중복")
    for r in results:
        if not (1 <= len(r["contexts"]) <= TOP_K):
            errors.append(f"{r['id']}: contexts 개수 {len(r['contexts'])}")
        if any(len(c) > MAX_PASSAGE for c in r["contexts"]):
            errors.append(f"{r['id']}: {MAX_PASSAGE}자 초과")
    return errors


def main():
    t0 = time.time()
    download_if_missing()
    template = json.load(open(TEMPLATE, encoding="utf-8"))["results"]

    chunks = chunk_pages(parse_pdf())
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    col = build_db(chunks, model)
    results = search_all(col, model, template)

    errors = check_format(results, len(template))
    body = json.dumps({"results": [{k: r[k] for k in ("id", "question", "contexts")} for r in results]},
                      ensure_ascii=False, indent=1)
    size = len(body.encode("utf-8"))
    if size > MAX_FILE_BYTES:
        errors.append(f"파일 크기 {size:,}B > 3MB")
    open(OUT, "w", encoding="utf-8").write(body)
    print(f"[5] 저장: {OUT} ({size / 1024:.0f}KB) · 형식 검사: {'통과' if not errors else errors}")

    rows = "".join(
        f"<details><summary><b>{r['id']}</b> {html.escape(r['question'])}</summary>"
        + "".join(f"<p><b>{i + 1}위 · p.{pg}</b><br>{html.escape(c)}</p>" for i, (c, pg) in enumerate(zip(r["contexts"], r["pages"])))
        + "</details>" for r in results)
    status = "통과" if not errors else "실패: " + html.escape("; ".join(errors[:10]))
    open(CHECK_HTML, "w", encoding="utf-8").write(
        "<!doctype html><meta charset=utf-8><title>submit_check</title>"
        "<style>body{font-family:'Malgun Gothic',sans-serif;max-width:960px;margin:24px auto;padding:0 16px}"
        "details{border-bottom:1px solid #ddd;padding:6px 0}p{font-size:14px;white-space:pre-wrap;background:#f6f6f6;padding:6px}</style>"
        f"<h1>제출 전 점검</h1><p>질문 {len(results)}개 · 청크 {len(chunks)}개 · 파일 {size / 1024:.0f}KB · 형식 검사: {status}</p>{rows}")
    print(f"[6] 점검 페이지: {CHECK_HTML}")
    print(f"완료: {time.time() - t0:.0f}초. 사이트에서 submission.json을 업로드하세요.")


if __name__ == "__main__":
    main()
