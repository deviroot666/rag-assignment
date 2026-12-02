"""run30 후보: 문서 쪽 doc2query(eval/doc_expand.json)를 임베딩 입력에 붙인 위계 임베딩 검색.
- 변형(EXPAND_VARIANT): path(기존 run10과 같음) | sum(+한 줄 설명) | q(+예상 질문 4개) | both(+설명+질문)
- 제출 본문(text)은 원문 그대로이고, 임베딩 입력(passage:)에만 붙인다. 질문 쪽은 바뀌지 않는다.
- 캐시: eval/expand_emb_<변형>.npy (git 제외)
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.path_index import EMBED_MODEL, _prefix  # noqa: E402

_st = {}


def passage_texts(variant, chunks, meta, exp):
    out = []
    for c, m in zip(chunks, meta):
        e = exp.get(c["id"])
        extra = ""
        if e and variant in ("sum", "both"):
            extra += e["summary"] + "\n"
        if e and variant in ("q", "both"):
            extra += "\n".join(e["questions"]) + "\n"
        out.append("passage: " + _prefix(m, "path") + extra + c["text"])
    return out


def load(variant=None):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    variant = variant or os.environ.get("EXPAND_VARIANT", "both")
    if _st.get("variant") == variant:
        return _st
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    exp = json.loads((HERE / "doc_expand.json").read_text(encoding="utf-8"))
    model = _st.get("model") or SentenceTransformer(EMBED_MODEL, device="cpu")
    cache = HERE / f"expand_emb_{variant}.npy"
    if cache.exists() and np.load(cache).shape[0] == len(chunks):
        emb = np.load(cache)
    else:
        emb = model.encode(passage_texts(variant, chunks, meta, exp), normalize_embeddings=True, batch_size=32)
        np.save(cache, emb)
    _st.update(variant=variant, model=model, chunks=chunks, emb=emb)
    return _st


def search_many(questions, k=5):
    import numpy as np
    s = load()
    q = s["model"].encode(["query: " + x for x in questions], normalize_embeddings=True)
    out = []
    for row in q @ s["emb"].T:
        idx = np.argsort(-row, kind="stable")[:k]
        out.append([{"text": s["chunks"][i]["text"][:500], "page": s["chunks"][i]["page"]} for i in idx])
    return out
