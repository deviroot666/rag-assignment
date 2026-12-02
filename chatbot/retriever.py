"""약관 검색기 (대회 run02 방식): e5-small 벡터 Top-30 -> bge-reranker-v2-m3 재순위 -> Top-K.

대회 폴더(rag/contest)를 import하지 않고 청크 파일만 복사해 쓴다(data/chunks.json).
청크마다 조항 라벨(제N조 제목)을 붙여 인용에 쓴다.
"""
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
BASE = Path(__file__).resolve().parent
CHUNKS = BASE / "data" / "chunks.json"
EMB = BASE / "data" / "chunk_emb.npy"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
N_CANDIDATES = 30

# 약관 목차(약관 9쪽)에서 읽은 구간별 시작 쪽. 같은 이름의 보험금이 여러 특약에 있어 근거마다 구간을 붙인다.
SECTIONS = [
    (1, "안내·요약(소비자 안내문)"), (32, "주계약 약관"), (83, "보철치료보장특약"), (117, "크라운치료보장특약"),
    (149, "특정임플란트치조골이식술치료보장특약"), (185, "보험금 대리청구 지정서비스특약"),
    (193, "신한단체취급보험료할인특약"), (197, "장애인전용보험전환특약"), (205, "특정신체부위·질병보장제한부 인수특약"),
    (221, "표준하체인수특약"), (231, "별첨(법 조문·분류표)"),
]
SECTION_NAMES = [n for _, n in SECTIONS]


def section_of(page):
    name = SECTIONS[0][1]
    for start, n in SECTIONS:
        if page >= start:
            name = n
    return name


CLAUSE_RE = re.compile(r"제\s?\d+\s?조\s?[\(（][^\)）]{1,30}[\)）]")
_s = {}


def _load_chunks():
    rows = json.loads(CHUNKS.read_text(encoding="utf-8"))
    last, last_page = "", None
    for r in rows:  # 조항 라벨: 청크 안의 마지막 '제N조(제목)', 없으면 같은 쪽 직전 청크 것만 이어받음(쪽이 다르면 비움)
        found = CLAUSE_RE.findall(r["text"])
        if found:
            last = re.sub(r"\s+", "", found[-1])
            last_page = r["page"]
        elif r["page"] != last_page:
            last = ""
        r["clause"] = last
        r["section"] = section_of(r["page"])
    return rows


def _state():
    if _s:
        return _s
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.manual_seed(42)
    rows = _load_chunks()
    device = "cuda" if torch.cuda.is_available() else "cpu"  # GPU가 있으면 사용 (재순위 지연 단축)
    emb_model = SentenceTransformer(EMBED_MODEL, device=device)
    if EMB.exists():
        emb = np.load(EMB)
    else:
        emb = emb_model.encode(["passage: " + r["text"] for r in rows], normalize_embeddings=True,
                               batch_size=32, show_progress_bar=False)
        np.save(EMB, emb)
    _s.update(rows=rows, emb=emb, emb_model=emb_model,
              ce=CrossEncoder(RERANK_MODEL, device=device, max_length=512,
                              model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {}))
    return _s


def warmup():
    _state()


def get_chunk(chunk_id):
    s = _state()
    return next((r for r in s["rows"] if r["id"] == chunk_id), None)


def get_page(page):
    """해당 쪽의 청크 전부 (조항 원문 확인용)."""
    return [r for r in _state()["rows"] if r["page"] == page]


def search(query, k=5, section=None):
    """질의 -> [{'id','page','section','clause','text','score'}] (재순위 점수 내림차순). section을 주면 그 구간(특약) 안에서만 찾는다."""
    s = _state()
    q = s["emb_model"].encode(["query: " + query], normalize_embeddings=True)[0]
    sims = s["emb"] @ q
    order = sims.argsort()[::-1]
    if section:  # 특약 필터: 구간 이름에 section 문자열이 들어간 청크만
        order = [i for i in order if section in s["rows"][i]["section"]]
    order = order[:N_CANDIDATES]
    cands = [s["rows"][i] for i in order]
    scores = s["ce"].predict([(query, c["text"]) for c in cands], batch_size=16, show_progress_bar=False)
    ranked = sorted(zip(cands, scores), key=lambda x: -float(x[1]))[:k]
    return [{"id": c["id"], "page": c["page"], "section": c["section"], "clause": c["clause"], "text": c["text"], "score": round(float(sc), 3)}
            for c, sc in ranked]
