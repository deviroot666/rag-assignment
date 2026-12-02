"""대회 리더보드 Baseline: 가장 기본 구성으로 질문 250개의 Top-5 청크를 뽑아 submission.json을 만든다.

구성
  - 파싱: pymupdf4llm (OCR 끔), 쪽별 Markdown (page_chunks=True로 쪽 번호를 지킨다)
  - 청킹: LangChain RecursiveCharacterTextSplitter 500자, 100자 겹침 (쪽 안에서 자름 → 청크마다 쪽 번호 하나)
  - 검색: Chroma(코사인) + intfloat/multilingual-e5-small, 문서 'passage: ' / 질문 'query: ' 접두어, Vector Top-5
출력 (모두 이 폴더)
  - parsed_pages.json : 쪽별 파싱 결과 (다시 실행할 때 재사용, --reparse로 다시 파싱)
  - chunks.jsonl      : 청크 (chunk_id · page · text)
  - chroma_db/        : 벡터 DB (컬렉션 baseline)
  - submission.json   : 제출 파일 {results: [{id, question, contexts[5]}]}
  - retrieval.json    : 질문별 Top-5의 chunk_id · page · score (submit_check.html용)
  - submit_check.html : 질문별 Top-5 원문과 쪽 번호 확인 화면
제출 전 형식 검사: id q001~q250, 중복 없음, contexts 5개·각 500자 이하, 파일 3MB 이하

실행 (rag 폴더에서): venv\\Scripts\\python.exe contest\\baseline.py   (--reparse: 파싱 다시, --rebuild: DB 다시)
"""

import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # 이 PC는 hf_xet DLL이 앱 제어 정책에 막힌다
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

HERE = Path(__file__).resolve().parent
PDF = HERE / "policy.pdf"
TEMPLATE = HERE / "submission_template.json"
PARSED = HERE / "parsed_pages.json"
CHUNKS = HERE / "chunks.jsonl"
DB_DIR = HERE / "chroma_db"
COLLECTION = "baseline"
SUBMISSION = HERE / "submission.json"
RETRIEVAL = HERE / "retrieval.json"
CHECK_HTML = HERE / "submit_check.html"

MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
TOP_K = 5
MAX_CONTEXT_CHARS = 500
MAX_FILE_BYTES = 3 * 1024 * 1024
N_QUESTIONS = 250


# ---------- 1. 파싱 ----------

def parse(force: bool) -> list[dict]:
    if PARSED.exists() and not force:
        pages = json.loads(PARSED.read_text(encoding="utf-8"))
        print(f"[파싱] 저장된 결과 사용: {len(pages)}쪽 ({PARSED.name})")
        return pages
    import pymupdf
    import pymupdf4llm
    t = time.perf_counter()
    with pymupdf.open(PDF) as doc:
        res = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False, force_ocr=False, show_progress=False)
    pages = [{"page": r["metadata"].get("page_number", i + 1) if isinstance(r.get("metadata"), dict) else i + 1,
              "text": r["text"]} for i, r in enumerate(res)]
    PARSED.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print(f"[파싱] pymupdf4llm(OCR 끔) {len(pages)}쪽, {sum(len(p['text']) for p in pages):,}자, {time.perf_counter() - t:.0f}초 → {PARSED.name}")
    return pages


# ---------- 2. 청킹 ----------

def chunk(pages: list[dict]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    rows = []
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            if piece.strip():
                rows.append({"chunk_id": f"p{p['page']:03d}-{len(rows) + 1:05d}", "page": p["page"], "text": piece})
    with CHUNKS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["text"]) for r in rows]
    print(f"[청킹] Recursive {CHUNK_SIZE}/{CHUNK_OVERLAP}: 청크 {len(rows)}개, 평균 {sum(lens) / len(lens):.0f}자, 최대 {max(lens)}자 → {CHUNKS.name}")
    return rows


# ---------- 3. 벡터 DB ----------

def get_model():
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cuda" if torch.cuda.is_available() else "cpu")


def build_db(rows: list[dict], model, force: bool):
    import chromadb
    client = chromadb.PersistentClient(path=str(DB_DIR))
    names = [c.name for c in client.list_collections()]
    if COLLECTION in names and not force:
        col = client.get_collection(COLLECTION, embedding_function=None)
        if col.count() == len(rows):
            print(f"[DB] 저장된 컬렉션 사용: {col.count()}개 청크")
            return col
    if COLLECTION in names:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    t = time.perf_counter()
    emb = model.encode([f"passage: {r['text']}" for r in rows], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    for i in range(0, len(rows), 1000):
        part = rows[i:i + 1000]
        col.add(ids=[r["chunk_id"] for r in part], embeddings=emb[i:i + 1000].tolist(),
                documents=[r["text"] for r in part], metadatas=[{"page": r["page"]} for r in part])
    print(f"[DB] Chroma(코사인) {col.count()}개 청크, 차원 {emb.shape[1]}, 임베딩 {time.perf_counter() - t:.0f}초 → {DB_DIR.name}/{COLLECTION}")
    return col


# ---------- 4. 검색 → 제출 파일 ----------

def search_all(questions: list[dict], model, col) -> list[dict]:
    t = time.perf_counter()
    qemb = model.encode([f"query: {q['question']}" for q in questions], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    res = col.query(query_embeddings=qemb.tolist(), n_results=TOP_K, include=["documents", "metadatas", "distances"])
    out = []
    for i, q in enumerate(questions):
        out.append({"id": q["id"], "question": q["question"],
                    "hits": [{"chunk_id": cid, "page": m["page"], "score": round(1 - dist, 4), "text": doc}
                             for cid, doc, m, dist in zip(res["ids"][i], res["documents"][i], res["metadatas"][i], res["distances"][i])]})
    print(f"[검색] 질문 {len(questions)}개 × Top-{TOP_K}, {time.perf_counter() - t:.1f}초")
    return out


def write_submission(found: list[dict]) -> None:
    sub = {"results": [{"id": f["id"], "question": f["question"], "contexts": [h["text"] for h in f["hits"]]} for f in found]}
    SUBMISSION.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    RETRIEVAL.write_text(json.dumps([{"id": f["id"], "hits": [{k: h[k] for k in ("chunk_id", "page", "score")} for h in f["hits"]]}
                                     for f in found], ensure_ascii=False), encoding="utf-8")


# ---------- 5. 형식 검사 ----------

def check_submission(path: Path, template: dict) -> list[str]:
    """제출 파일 형식 검사. 문제 목록을 돌려준다(비어 있으면 통과)."""
    errors = []
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        errors.append(f"파일 크기 {size:,}바이트 > 3MB({MAX_FILE_BYTES:,})")
    try:
        sub = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return errors + [f"JSON 파싱 실패: {e}"]
    rows = sub.get("results") if isinstance(sub, dict) else None
    if not isinstance(rows, list):
        return errors + ["최상위에 results 목록이 없음 (템플릿과 같은 구조여야 함)"]
    ids = [r.get("id") for r in rows]
    expect = [f"q{i:03d}" for i in range(1, N_QUESTIONS + 1)]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errors.append(f"중복 id {len(dup)}개: {dup[:5]}")
    missing = sorted(set(expect) - set(ids))
    extra = sorted(set(ids) - set(expect))
    if missing:
        errors.append(f"빠진 id {len(missing)}개: {missing[:5]}")
    if extra:
        errors.append(f"q001~q{N_QUESTIONS:03d} 밖의 id {len(extra)}개: {extra[:5]}")
    if len(rows) != N_QUESTIONS:
        errors.append(f"문항 수 {len(rows)} ≠ {N_QUESTIONS}")
    tq = {r["id"]: r["question"] for r in template["results"]}
    for r in rows:
        ctx = r.get("contexts")
        if not isinstance(ctx, list) or len(ctx) != TOP_K:
            errors.append(f"{r.get('id')}: contexts가 {TOP_K}개가 아님 ({len(ctx) if isinstance(ctx, list) else type(ctx).__name__})")
            continue
        for j, c in enumerate(ctx, 1):
            if not isinstance(c, str) or not c.strip():
                errors.append(f"{r['id']}: contexts[{j}]가 빈 문자열이거나 문자열이 아님")
            elif len(c) > MAX_CONTEXT_CHARS:
                errors.append(f"{r['id']}: contexts[{j}] {len(c)}자 > {MAX_CONTEXT_CHARS}자")
        if r.get("id") in tq and r.get("question") != tq[r["id"]]:
            errors.append(f"{r['id']}: question이 템플릿과 다름")
    return errors


# ---------- 6. 확인 화면 ----------

def write_check_html(found: list[dict], errors: list[str], stats: dict) -> None:
    pages_hit = {}
    for f in found:
        for h in f["hits"]:
            pages_hit[h["page"]] = pages_hit.get(h["page"], 0) + 1
    top_pages = sorted(pages_hit.items(), key=lambda x: -x[1])[:12]
    blocks = []
    for f in found:
        cards = "".join(
            f'<div class="hit"><div class="meta"><b>{i}</b><span class="pg">p.{h["page"]}</span>'
            f'<span>유사도 {h["score"]:.3f}</span><span class="id">{h["chunk_id"]}</span><span>{len(h["text"])}자</span></div>'
            f'<div class="tx">{html.escape(h["text"])}</div></div>' for i, h in enumerate(f["hits"], 1))
        pages = " ".join(f'<span class="pg">p.{h["page"]}</span>' for h in f["hits"])
        blocks.append(f'<details class="q" id="{f["id"]}" data-text="{html.escape(f["id"] + " " + f["question"])}">'
                      f'<summary><span class="qid">{f["id"]}</span><span class="qq">{html.escape(f["question"])}</span>'
                      f'<span class="pgs">{pages}</span><span class="s1">{f["hits"][0]["score"]:.3f}</span></summary>'
                      f'<div class="hits">{cards}</div></details>')
    status = ('<div class="ok">✓ 형식 검사 통과</div>' if not errors else
              '<div class="bad">✗ 형식 검사 실패<ul>' + "".join(f"<li>{html.escape(e)}</li>" for e in errors[:30]) + "</ul></div>")
    checks = "".join(f"<li>{html.escape(k)}: <b>{html.escape(str(v))}</b></li>" for k, v in stats.items())
    tops = " ".join(f'<span class="pg">p.{p} <small>×{n}</small></span>' for p, n in top_pages)
    page = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baseline 제출 확인</title>
<style>
  :root {{ --bg:#f5f6f8; --panel:#fff; --line:#dfe3e8; --fg:#1d2127; --muted:#626b76; --accent:#1f5fbf; --ok:#17803d; --bad:#b42318; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181c; --panel:#1f2228; --line:#30353d; --fg:#e7eaee; --muted:#9aa3ad; --accent:#7fb0ff; --ok:#5fcf86; --bad:#ff8a80; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font-family:"Pretendard","Malgun Gothic",system-ui,sans-serif; }}
  header {{ position:sticky; top:0; z-index:2; background:var(--panel); border-bottom:1px solid var(--line); padding:12px max(16px,2vw); display:flex; flex-direction:column; gap:8px; }}
  h1 {{ font-size:17px; margin:0; }}
  .sub {{ font-size:12px; color:var(--muted); margin:0; }}
  .row {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; }}
  #f {{ flex:1; min-width:220px; font:inherit; padding:7px 10px; border:1px solid var(--line); border-radius:7px; background:var(--panel); color:var(--fg); }}
  button {{ font:inherit; font-size:12px; padding:6px 10px; border:1px solid var(--line); border-radius:7px; background:var(--panel); color:var(--fg); cursor:pointer; }}
  main {{ padding:14px max(16px,2vw); display:flex; flex-direction:column; gap:10px; }}
  .summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; }}
  .box {{ background:var(--panel); border:1px solid var(--line); border-radius:9px; padding:10px 14px; font-size:13px; }}
  .box ul {{ margin:6px 0 0; padding-left:18px; line-height:1.7; }}
  .ok {{ color:var(--ok); font-weight:700; }} .bad {{ color:var(--bad); font-weight:700; }}
  .q {{ background:var(--panel); border:1px solid var(--line); border-radius:9px; }}
  .q summary {{ display:grid; grid-template-columns:52px minmax(0,1fr) auto 52px; gap:10px; align-items:center; padding:9px 12px; cursor:pointer; font-size:13px; }}
  .qid {{ color:var(--muted); font-weight:700; }}
  .qq {{ line-height:1.45; }}
  .pgs {{ display:flex; gap:3px; flex-wrap:wrap; justify-content:flex-end; }}
  .pg {{ display:inline-block; font-size:11px; padding:1px 6px; border-radius:4px; background:color-mix(in srgb, var(--accent) 14%, transparent); color:var(--accent); font-variant-numeric:tabular-nums; }}
  .s1 {{ font-size:12px; color:var(--muted); font-variant-numeric:tabular-nums; text-align:right; }}
  .hits {{ padding:0 12px 12px; display:flex; flex-direction:column; gap:8px; }}
  .hit {{ border:1px solid var(--line); border-radius:7px; padding:8px 10px; }}
  .meta {{ display:flex; gap:8px; align-items:center; font-size:11px; color:var(--muted); margin-bottom:4px; font-variant-numeric:tabular-nums; }}
  .meta b {{ color:var(--fg); font-size:13px; }}
  .meta .id {{ opacity:.8; }}
  .tx {{ font-size:12px; line-height:1.55; white-space:pre-wrap; word-break:break-word; }}
  @media (max-width:640px) {{ .q summary {{ grid-template-columns:44px minmax(0,1fr); }} .pgs, .s1 {{ grid-column:2; justify-content:flex-start; text-align:left; }} }}
</style></head><body>
<header>
  <h1>Baseline 제출 확인 · submission.json</h1>
  <p class="sub">pymupdf4llm(OCR 끔) → Recursive {CHUNK_SIZE}자/{CHUNK_OVERLAP}자 겹침 → Chroma + {MODEL_NAME} Vector Top-{TOP_K}. 질문을 누르면 Top-5 원문이 펼쳐진다. 오른쪽 숫자는 1위 유사도.</p>
  <div class="row"><input id="f" placeholder="질문·id 검색 (예: 임플란트, q120)" autocomplete="off"><button id="open">모두 펼치기</button><button id="close">모두 접기</button><span class="sub" id="cnt"></span></div>
</header>
<main>
  <div class="summary">
    <div class="box">{status}<ul>{checks}</ul></div>
    <div class="box"><b>Top-5에 자주 나온 쪽</b><div class="row" style="margin-top:6px">{tops}</div></div>
  </div>
  {"".join(blocks)}
</main>
<script>
  const qs = [...document.querySelectorAll('.q')];
  const cnt = document.getElementById('cnt');
  const upd = () => {{ const v = document.getElementById('f').value.trim().toLowerCase(); let n = 0;
    qs.forEach(q => {{ const hit = !v || q.dataset.text.toLowerCase().includes(v); q.hidden = !hit; n += hit; }}); cnt.textContent = `${{n}} / ${{qs.length}}문항`; }};
  document.getElementById('f').addEventListener('input', upd);
  document.getElementById('open').onclick = () => qs.forEach(q => {{ if (!q.hidden) q.open = true; }});
  document.getElementById('close').onclick = () => qs.forEach(q => q.open = false);
  upd();
</script>
</body></html>"""
    CHECK_HTML.write_text(page, encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    questions = template["results"]
    pages = parse(a.reparse)
    rows = chunk(pages)
    model = get_model()
    col = build_db(rows, model, a.rebuild or a.reparse)
    found = search_all(questions, model, col)
    write_submission(found)
    errors = check_submission(SUBMISSION, template)
    size = SUBMISSION.stat().st_size
    ctx_lens = [len(h["text"]) for f in found for h in f["hits"]]
    stats = {"문항 수": len(found), "id 범위": f"{found[0]['id']} ~ {found[-1]['id']}",
             "contexts 길이": f"최소 {min(ctx_lens)}자 · 최대 {max(ctx_lens)}자 (제한 {MAX_CONTEXT_CHARS}자)",
             "파일 크기": f"{size / 1024 / 1024:.2f}MB (제한 3MB)", "청크 수": len(rows), "파싱 쪽 수": len(pages)}
    write_check_html(found, errors, stats)
    print(f"[제출] {SUBMISSION.name} {size / 1024 / 1024:.2f}MB · 확인 화면 {CHECK_HTML.name}")
    if errors:
        print("[검사] 실패:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("[검사] 통과: id q001~q250 · 중복 없음 · contexts 5개 · 각 500자 이하 · 3MB 이하")


if __name__ == "__main__":
    main()
