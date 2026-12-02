"""제출용 검색(run15~19 계열): rerank_embed_sweep.py의 fuzzy 채점과 같은 순서로 동작한다.
1) 임베딩(EMBED, VARIANT 접두어)으로 질문-청크 유사도 → 특약(줄임말 포함)이 감지되면 그 특약 쪽 범위 청크를 먼저, 상위 N개 후보
2) 재순위 모델(RERANKER)로 점수 → 3) 감지된 특약 범위 후보를 앞세워 Top-k
환경 변수: FR_EMBED(기본 intfloat/multilingual-e5-small), FR_VARIANT(path), FR_RERANKER(nlpai-lab/KURE-Reranker-nano), FR_N(30), FR_DEVICE(cuda)
사용: FR_N=30 python eval/make_submission.py --run run16 --retriever eval.final_retriever:search_many
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.path_index import _prefix  # noqa: E402

EMBED = os.environ.get("FR_EMBED", "intfloat/multilingual-e5-small")
VARIANT = os.environ.get("FR_VARIANT", "path")
RERANKER = os.environ.get("FR_RERANKER", "nlpai-lab/KURE-Reranker-nano")
N = int(os.environ.get("FR_N", "30"))
DEVICE = os.environ.get("FR_DEVICE", "cuda")
EMBED_DEVICE = os.environ.get("FR_EMBED_DEVICE", DEVICE)  # GPU 메모리가 모자라면 임베딩만 cpu로(bge-m3는 fp32 약 2.2GB)
BETA = float(os.environ.get("FR_BETA", "0"))  # run22: 0.1
# 여러 임베딩 병렬 후보: "모델:접두어변형,모델:접두어변형" (없으면 FR_EMBED 하나). run22: "BAAI/bge-m3:plain,intfloat/multilingual-e5-small:path"
EMBEDS = [tuple(x.rsplit(":", 1)) for x in os.environ["FR_EMBEDS"].split(",")] if os.environ.get("FR_EMBEDS") else [(EMBED, VARIANT)]
BONUS = float(os.environ.get("FR_BONUS", "0"))  # run22: 0.3 (교집합 가산)
AGREE_TOP = int(os.environ.get("FR_AGREE_TOP", "20"))
CAND_KEEP = int(os.environ.get("FR_CAND_KEEP", "10"))
RERANK_PREFIX = os.environ.get("FR_RERANK_PREFIX", "0") == "1"  # run20: 재순위 입력에만 위계 접두어(제출 본문은 원문)
# run31: 특약 미지정 질문의 특약 혼동 보정(eval/clause_prior_exp.py adjust). 보통약관 우선 δ, 구획 다수결 λ. 둘 다 0이면 꺼짐
CLAUSE_DELTA = float(os.environ.get("FR_CLAUSE_DELTA", "0"))
CLAUSE_LAMBDA = float(os.environ.get("FR_CLAUSE_LAMBDA", "0"))
# run39: 제출 본문 이웃 채움(eval/fill.py). none/back/front/both/qwin. 순위는 그대로, 상위 k개 본문만 500자까지 채운다
FILL = os.environ.get("FR_FILL", "none")
# 재순위 입력 본문 정리(run58~): "ext"면 확장 기호 정리(eval/fill.py clean_ext)를 거친 본문을 재순위기에 넣는다. 제출 본문과는 별개
RERANK_CLEAN = os.environ.get("FR_RERANK_CLEAN", "")
LAST_CANDS = []
LAST_FULL = []  # 질문별 후보 전체(N개)의 재순위 원점수: 순위를 바꾸는 실험(RRF 결합 등)을 재순위 없이 다시 하려고 저장


def search_many(questions, k=5):
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.manual_seed(42)
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta_path = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    # 1단계: 임베딩마다 후보 N개(특약 범위 우선). 여러 임베딩이면 병렬 후보로 합친다(run22)
    per_embed = []
    for name, variant in EMBEDS:
        meta = meta_path if variant != "plain" else [{}] * len(chunks)
        qp, pp = ("query: ", "passage: ") if "e5" in name.lower() else ("", "")
        em = SentenceTransformer(name, device=EMBED_DEVICE)
        em.max_seq_length = min(em.max_seq_length or 512, 512)
        emb = em.encode([pp + _prefix(m, variant) + c["text"] for c, m in zip(chunks, meta)], normalize_embeddings=True, batch_size=16)
        sims = em.encode([qp + q for q in questions], normalize_embeddings=True) @ emb.T
        lists = []
        for q, s in zip(questions, sims):
            order = np.argsort(-s, kind="stable")
            secs = detect_fuzzy(q)
            if secs:
                inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
                order = inside + [i for i in order if i not in set(inside)]
            lists.append([int(i) for i in order[:N]])
        per_embed.append(lists)
        del em
        torch.cuda.empty_cache()
    # 합집합 후보와 임베딩별 순위(없으면 N+1)
    cands = []
    for qi in range(len(questions)):
        ranks = {}
        for e, lists in enumerate(per_embed):
            for r, ci in enumerate(lists[qi]):
                ranks.setdefault(ci, [N + 1] * len(per_embed))[e] = r + 1
        cands.append([{"ci": ci, "text": chunks[ci]["text"][:500], "page": chunks[ci]["page"], "ranks": rk} for ci, rk in ranks.items()])
    ce = CrossEncoder(RERANKER, device=DEVICE, max_length=512)
    rp = (lambda p: _prefix(meta_path[p["ci"]], "path")) if RERANK_PREFIX else (lambda p: "")
    if RERANK_CLEAN == "ext":
        from eval.fill import clean_ext
        body = lambda p: clean_ext(p["text"]).strip()  # noqa: E731
    else:
        body = lambda p: p["text"]  # noqa: E731
    pairs = [(q, rp(p) + body(p)) for q, pl in zip(questions, cands) for p in pl]
    sc = []
    for b in range(0, len(pairs), 480):
        sc.extend(float(x) for x in ce.predict(pairs[b:b + 480], batch_size=16, show_progress_bar=False))
    out, i = [], 0
    LAST_CANDS.clear()
    LAST_FULL.clear()
    for q, pl in zip(questions, cands):
        raw = [sc[i + j] for j in range(len(pl))]
        i += len(pl)
        LAST_FULL.append([{"ci": p["ci"], "page": p["page"], "ranks": p["ranks"], "score": x} for p, x in zip(pl, raw)])
        m = sum(raw) / len(raw)
        sd = (sum((x - m) ** 2 for x in raw) / len(raw)) ** 0.5 or 1.0
        row = []
        for p, x in zip(pl, raw):
            # 표준화한 재순위 점수 - BETA*log(가장 좋은 1단계 순위) + 모든 임베딩이 상위 AGREE_TOP 안에 뽑았으면 BONUS(교집합 가산)
            s = (x - m) / sd - BETA * math.log(min(p["ranks"]))
            if len(p["ranks"]) > 1 and all(r <= AGREE_TOP for r in p["ranks"]):
                s += BONUS
            row.append({"text": p["text"], "page": p["page"], "score": s})
        if CLAUSE_DELTA or CLAUSE_LAMBDA:
            from eval.clause_prior_exp import adjust
            row = adjust(q, row, CLAUSE_DELTA, CLAUSE_LAMBDA)
        order = rerank_filtered(q, row, len(row), k=len(row), detector=detect_fuzzy)
        LAST_CANDS.append(order[:CAND_KEEP])  # Opus 재순위 등 후속 단계용 상위 후보
        top = order[:k]
        if FILL != "none":
            from eval.fill import bge_embed, fill
            emb_fn = bge_embed(EMBED_DEVICE) if FILL == "qwin" else None
            top = [fill(q, p, FILL, emb_fn) for p in top]
        out.append(top)
    return out
