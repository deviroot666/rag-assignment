"""run13: 임베딩 모델을 바꿔 뽑은 후보 N개를 재순위하고, 평가셋 5개(바텀업/탑다운/홀드아웃/탑다운2/synth)로 채점한다.
임베딩·재순위 모두 GPU 가능(.venv-gpu). 재순위 점수는 runs/<run>/rerank_cache.json에 저장해 특약 이름 제한(filter)은 재실행 없이 채점한다.
사용: python eval/rerank_embed_sweep.py --run run13 --embed BAAI/bge-m3 [--variant plain|path] [--reranker BAAI/bge-reranker-v2-m3] [--n 30] [--device cuda]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.path_index import _prefix  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json",
        "탑다운2": "eval_set_topdown2.json", "synth": "eval_set_synth.json"}


def score_all(a, out):
    cache = out / "rerank_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.manual_seed(42)
    chunks = sorted(json.loads((HERE / a.chunks).read_text(encoding="utf-8")), key=lambda x: x["id"])
    if a.variant == "plain":
        meta = [{}] * len(chunks)
    else:  # 위계 접두어는 baseline 청크의 메타(chunks_meta.json)에만 있다
        meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    e5 = "e5" in a.embed.lower()
    qp, pp = ("query: ", "passage: ") if e5 else ("", "")
    em = SentenceTransformer(a.embed, device=a.device)
    em.max_seq_length = min(em.max_seq_length or 512, 512)
    ex = {}
    if a.expand:  # run23: 임베딩 입력에만 Haiku가 만든 예상 질문·한 줄 설명을 붙인다(재순위 입력과 제출 본문은 원문)
        ex = json.loads((HERE / "doc_expand.json").read_text(encoding="utf-8"))

    def _exp(c):
        d = ex.get(c["id"])
        return "" if not d else "\n[요약] " + d["summary"] + "\n[예상 질문] " + " / ".join(d["questions"])

    emb = em.encode([pp + _prefix(m, a.variant) + c["text"] + _exp(c) for c, m in zip(chunks, meta)],
                    normalize_embeddings=True, batch_size=16)
    # 1단계: 모든 셋의 후보를 먼저 뽑고 임베딩 모델을 내려 GPU 메모리를 비운다(6GB GPU에 두 모델을 같이 올리면 매우 느려짐)
    allc = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        qs = [i["question"] for i in items]
        sims = em.encode([qp + q for q in qs], normalize_embeddings=True) @ emb.T
        rows = []
        for q, s in zip(qs, sims):
            order = np.argsort(-s, kind="stable")
            secs = detect_fuzzy(q) if a.section_cands else []
            if secs:  # run15: 특약이 감지되면 그 특약 쪽 범위 안 청크에서만 후보를 뽑는다(같은 문구가 여러 특약에 반복되므로)
                inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
                order = inside + [i for i in order if i not in set(inside)]
            rows.append([{"text": chunks[i]["text"][:500], "page": chunks[i]["page"]} for i in order[:a.n]])
        allc[name] = (qs, rows)
    del em
    torch.cuda.empty_cache()
    print("후보 생성 완료", flush=True)
    ce = CrossEncoder(a.reranker, device=a.device, max_length=512)
    data = {}
    for name, (qs, cands) in allc.items():
        t = time.time()
        pairs = [(q, p["text"]) for q, pl in zip(qs, cands) for p in pl]
        sc = []
        for b in range(0, len(pairs), 480):
            sc.extend(ce.predict(pairs[b:b + 480], batch_size=16, show_progress_bar=False))
            print(f"  {name} {min(b + 480, len(pairs))}/{len(pairs)} ({time.time() - t:.0f}초)", flush=True)
        rows, i = [], 0
        for pl in cands:
            rows.append([{**p, "score": float(sc[i + j])} for j, p in enumerate(pl)])
            i += len(pl)
        data[name] = rows
        print(f"{name} 계산 완료 ({time.time() - t:.0f}초)", flush=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--variant", default="plain")
    ap.add_argument("--chunks", default="chunks_baseline.json", help="eval/ 아래 청크 파일 (예: chunks_window.json)")
    ap.add_argument("--section-cands", action="store_true", help="특약 감지(줄임말 포함) 시 그 특약 범위에서 후보를 뽑는다")
    ap.add_argument("--expand", action="store_true", help="eval/doc_expand.json(Haiku 예상 질문·요약)을 임베딩 입력에 붙인다")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    data = score_all(a, out)
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    for label in ("plain", "filter", "fuzzy"):
        line = [f"{a.run} {label} N={a.n}"]
        for name, fname in SETS.items():
            items = json.loads((HERE / fname).read_text(encoding="utf-8"))
            if label == "plain":
                ret = [[{"text": p["text"], "page": p["page"]} for p in sorted(r[:a.n], key=lambda p: -p["score"])[:5]] for r in data[name]]
            else:
                det = detect_fuzzy if label == "fuzzy" else None
                ret = [rerank_filtered(it["question"], r, a.n, detector=det) for it, r in zip(items, data[name])]
            m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
