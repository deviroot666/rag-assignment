"""run35 1~2단계: bge-m3(접두어 없음) 임베딩으로 후보 N개(특약이 감지되면 그 특약 쪽 범위 우선) → KURE-Reranker-nano가
위계 접두어를 붙인 입력으로 점수를 매겨 runs/<run>/rerank_cache.json(rerank_prefix_exp와 같은 형식)에 저장한다. 자체 평가셋 5개만 처리한다.
사용: python eval/gen_cands.py --n 100 --run run35   (GPU, 임베딩을 내린 뒤 재순위)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--run", default="run35")
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--reranker", default="nlpai-lab/KURE-Reranker-nano")
    a = ap.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.manual_seed(42)
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}
    qs = [it["question"] for v in sets.values() for it in v]
    em = SentenceTransformer(a.embed, device="cuda")
    em.max_seq_length = 512
    emb = em.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=16)
    sims = em.encode(qs, normalize_embeddings=True) @ emb.T
    del em
    torch.cuda.empty_cache()
    lists = []
    for q, s in zip(qs, sims):
        order = list(np.argsort(-s, kind="stable"))
        secs = detect_fuzzy(q)
        if secs:
            inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
            ins = set(inside)
            order = inside + [i for i in order if i not in ins]
        lists.append([int(i) for i in order[:a.n]])
    ce = CrossEncoder(a.reranker, device="cuda", max_length=512)
    out, pos = {}, 0
    for name, items in sets.items():
        t = time.time()
        L = lists[pos:pos + len(items)]
        pairs = [(it["question"], _prefix(meta[ci], "path") + chunks[ci]["text"][:500]) for it, row in zip(items, L) for ci in row]
        sc = []
        for b in range(0, len(pairs), 480):
            sc.extend(float(x) for x in ce.predict(pairs[b:b + 480], batch_size=16, show_progress_bar=False))
        rows, i = [], 0
        for row in L:
            rows.append([{"text": chunks[ci]["text"][:500], "page": chunks[ci]["page"], "ci": ci, "emb_rank": r + 1, "score": sc[i + r]} for r, ci in enumerate(row)])
            i += len(row)
        out[name] = rows
        pos += len(items)
        print(f"{name} 완료 ({time.time() - t:.0f}초)", flush=True)
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    (d / "rerank_cache.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("저장:", d / "rerank_cache.json")


if __name__ == "__main__":
    main()
