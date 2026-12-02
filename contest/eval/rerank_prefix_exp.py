"""run20/run22: 재순위 입력에 위계 접두어를 붙이는 실험과 1단계 순위 섞기(BETA) 훑기.
- run20: 원본 run(기본 run19)의 후보 50개를 그대로 두고, 재순위 입력 본문 앞에 `[특약 > 관 > 조]` 접두어를 붙여 점수를 다시 매긴다(제출 본문은 원문 유지).
- run22: 재순위 점수(표준화) - BETA * log(후보 순서)를 후보별 오프라인 채점한다. 후보 순서는 임베딩 순위(특약 범위 우선)다.
사용: python eval/rerank_prefix_exp.py prefix --src run19 --run run20 [--reranker nlpai-lab/KURE-Reranker-nano]
      python eval/rerank_prefix_exp.py beta --src run19 [--betas 0 0.05 0.1 0.2 0.3]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def load(run):
    return json.loads((HERE.parent / "runs" / run / "rerank_cache.json").read_text(encoding="utf-8"))


def prefix_map():
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in meta}
    return {(c["text"][:500], c["page"]): _prefix(by_id[c["id"]], "path") for c in chunks}


def score_prefix(src, model, device, out):
    cache = out / "rerank_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    pm = prefix_map()
    ce = CrossEncoder(model, device=device, max_length=512)
    data = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        t = time.time()
        pairs = [(it["question"], pm.get((p["text"], p["page"]), "") + p["text"]) for it, row in zip(items, src[name]) for p in row]
        sc = []
        for b in range(0, len(pairs), 480):
            sc.extend(float(x) for x in ce.predict(pairs[b:b + 480], batch_size=16, show_progress_bar=False))
        rows, i = [], 0
        for row in src[name]:
            rows.append([{"text": p["text"], "page": p["page"], "score": sc[i + j]} for j, p in enumerate(row)])
            i += len(row)
        data[name] = rows
        print(f"{name} 계산 완료 ({time.time() - t:.0f}초)", flush=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def report(label, data, beta=0.0):
    ranges = load_clause_ranges()
    line = [label]
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        ret = []
        for it, r in zip(items, data[name]):
            raw = [p["score"] for p in r]
            m = sum(raw) / len(raw)
            sd = (sum((x - m) ** 2 for x in raw) / len(raw)) ** 0.5 or 1.0
            row = [{**p, "score": (p["score"] - m) / sd - beta * math.log(j + 1)} for j, p in enumerate(r)]
            ret.append(rerank_filtered(it["question"], row, len(row), detector=detect_fuzzy))
        mt, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
        line.append(f"{name} {mt['MRR@5']:.4f}/{mt['Hit@1']:.3f}/{mt['Hit@5']:.3f}")
    print(" | ".join(line), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prefix", "beta"])
    ap.add_argument("--src", default="run19")
    ap.add_argument("--run", default="run20")
    ap.add_argument("--reranker", default="nlpai-lab/KURE-Reranker-nano")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--betas", type=float, nargs="+", default=[0, 0.05, 0.1, 0.2, 0.3, 0.5])
    a = ap.parse_args()
    src = load(a.src)
    if a.mode == "prefix":
        out = HERE.parent / "runs" / a.run
        out.mkdir(parents=True, exist_ok=True)
        data = score_prefix(src, a.reranker, a.device, out)
        report(f"{a.src} 원문 fuzzy", src)
        report(f"{a.run} 접두어 fuzzy", data)
    else:
        for b in a.betas:
            report(f"{a.src} BETA={b}", src, b)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
