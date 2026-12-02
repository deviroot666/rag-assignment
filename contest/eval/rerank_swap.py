"""재순위 모델 교체 비교: 다른 run의 후보(rerank_cache.json의 text/page)를 그대로 두고 재순위 모델만 바꿔 점수를 다시 매긴다.
사용: python eval/rerank_swap.py --src run15 --run run16 --reranker nlpai-lab/KURE-Reranker-nano [--device cuda]
결과 캐시: runs/<run>/rerank_cache.json (git 제외). 채점은 plain / fuzzy(특약 줄임말 감지 포함 제한).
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
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def score(src, model, device, out):
    cache = out / "rerank_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    ce = CrossEncoder(model, device=device, max_length=512)
    data = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        t = time.time()
        pairs = [(it["question"], p["text"]) for it, row in zip(items, src[name]) for p in row]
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


def report(label, data, n=None):
    """n이 없으면 후보 전체(원본 run의 후보 수: run15는 30, run18은 50)를 쓴다."""
    ranges = load_clause_ranges()
    line = [label]
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        ret = [rerank_filtered(it["question"], r, n or len(r), detector=detect_fuzzy) for it, r in zip(items, data[name])]
        m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
        line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
    print(" | ".join(line), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--reranker", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    src = json.loads((HERE.parent / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    data = score(src, a.reranker, a.device, out)
    report(f"{a.run} fuzzy ({a.reranker})", data)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
