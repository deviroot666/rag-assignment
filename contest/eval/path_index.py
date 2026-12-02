"""run10 후보: 청크마다 약관 위계(특약 > 관 > 조)를 추적해 객체(메타데이터)로 기록하고, 임베딩 입력에 위계·해시태그를 붙여 벡터 검색을 시험한다.
- 위계는 policy.pdf 구조에서만 만든다(clause_map.json의 구획, '제N관' 줄, '제N조 제목' 줄). 질문은 보지 않는다.
- 청크 앞의 마지막 관·조 제목을 쪽을 넘어 이어받는다(조항이 여러 쪽에 걸쳐도 같은 조로 기록).
- 제출 본문은 바꾸지 않고, 임베딩 입력(passage:)에만 접두어를 붙인다.
- 메타데이터: eval/chunks_meta.json (본문 없음). 임베딩 변형: EMBED_VARIANT = plain | path | tag | section
사용: python eval/path_index.py --build        (메타데이터 생성)
      EMBED_VARIANT=path python eval/diagnose.py --retriever eval.path_index:search_many --kmax 50
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_chunker import NOISE_RE, _heading  # noqa: E402

GWAN_RE = re.compile(r"^[#\-\*\s]*(제\s*\d+\s*관)\s+(\S[^\n]{0,30})$")
EMBED_MODEL = "intfloat/multilingual-e5-small"
_sections = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]


def _section(page):
    return next(s for s in _sections if s["start"] <= page <= s["end"])


def _events(text):
    """쪽 본문에서 (문자 위치, 종류, 값) 목록: 종류는 gwan 또는 jo."""
    ev, pos = [], 0
    for ln in text.split("\n"):
        s = ln.strip()
        if s and not NOISE_RE.match(s):
            m = GWAN_RE.match(s)
            if m and len(re.findall(r"제\s*\d+\s*관", s)) == 1:
                ev.append((pos, "gwan", re.sub(r"\s+", "", m.group(1)) + " " + m.group(2).strip()))
            else:
                h = _heading(ln)
                if h:
                    ev.append((pos, "jo", h))
        pos += len(ln) + 1
    return ev


def build_meta():
    pages = json.loads((HERE / "pages_text.json").read_text(encoding="utf-8"))
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    ptext = {p["page"]: p["text"] for p in pages}
    evs = {p["page"]: _events(p["text"]) for p in pages}
    # 쪽 시작 시점의 (관, 조) 상태: 특약 구획이 바뀌면 초기화
    state, start_state, cur_sec = {"gwan": "", "jo": ""}, {}, None
    for p in pages:
        sec = _section(p["page"])["name"]
        if sec != cur_sec:
            state, cur_sec = {"gwan": "", "jo": ""}, sec
        start_state[p["page"]] = dict(state)
        for _, kind, val in evs[p["page"]]:
            state[kind] = val
            if kind == "gwan":
                state["jo"] = ""
    meta = []
    for c in sorted(chunks, key=lambda x: x["id"]):
        page, text = c["page"], ptext.get(c["page"], "")
        off = max(text.find(c["text"][:30]), 0)
        st = dict(start_state[page])
        for pos, kind, val in evs[page]:
            if pos <= off:
                st[kind] = val
                if kind == "gwan":
                    st["jo"] = ""
        sec = _section(page)
        tags = ["#" + re.sub(r"\s+", "", sec["name"])]
        for key in ("gwan", "jo"):
            if st[key]:
                tags.append("#" + re.sub(r"\s+", "_", st[key]))
        meta.append({"id": c["id"], "page": page, "section": sec["name"], "kind": sec["kind"],
                     "gwan": st["gwan"], "jo": st["jo"], "depth": 1 + bool(st["gwan"]) + bool(st["jo"]), "tags": tags})
    (HERE / "chunks_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _prefix(m, variant):
    if variant == "plain":
        return ""
    if variant == "section":
        return f"[{m['section']}]\n"
    if variant == "tag":
        return " ".join(m["tags"]) + "\n"
    return "[" + " > ".join(x for x in (m["section"], m["gwan"], m["jo"]) if x) + "]\n"


_st = {}


def _load(variant):
    import random

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    if _st.get("variant") == variant:
        return
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    model = _st.get("model") or SentenceTransformer(EMBED_MODEL, device="cpu")
    cache = HERE / f"path_emb_{variant}.npy"
    if cache.exists() and np.load(cache).shape[0] == len(chunks):
        emb = np.load(cache)
    else:
        emb = model.encode(["passage: " + _prefix(m, variant) + c["text"] for c, m in zip(chunks, meta)],
                           normalize_embeddings=True, batch_size=32)
        np.save(cache, emb)
    _st.update(variant=variant, model=model, chunks=chunks, emb=emb)


def search_many(questions, k=5):
    import numpy as np
    _load(os.environ.get("EMBED_VARIANT", "path"))
    q = _st["model"].encode(["query: " + x for x in questions], normalize_embeddings=True)
    sims = q @ _st["emb"].T
    out = []
    for row in sims:
        idx = np.argsort(-row, kind="stable")[:k]
        out.append([{"text": _st["chunks"][i]["text"][:500], "page": _st["chunks"][i]["page"]} for i in idx])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--build" in sys.argv:
        m = build_meta()
        from collections import Counter
        print("청크", len(m), "| 깊이 분포", dict(Counter(x["depth"] for x in m)),
              "| 조 기록 있음", sum(bool(x["jo"]) for x in m))
