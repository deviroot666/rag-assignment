"""run07: 재순위 후보 수(N) 조정. 후보 50개를 한 번만 재순위해 점수를 저장하고, N을 바꿔가며 오프라인으로 다시 채점한다.
- 후보는 baseline 벡터 검색 순서의 앞 N개이고, 재순위 점수는 같은 질문-구간 쌍이면 N과 무관하게 같다.
- N은 바텀업·탑다운 점수만 보고 고른다. 홀드아웃은 고른 N에 대해서만 점수를 출력한다.
사용: python eval/rerank_n_sweep.py --run run07 --ns 10 15 20 30 50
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
from eval import baseline_retriever  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402
from eval.run_all import SETS  # noqa: E402

NMAX = 50


def score_all(run_dir):
    cache = run_dir / "rerank_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    ce = _model()
    data = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        qs = [i["question"] for i in items]
        t = time.time()
        cands = baseline_retriever.search_many(qs, k=NMAX)
        pairs = [(q, p["text"]) for q, pl in zip(qs, cands) for p in pl]
        sc = ce.predict(pairs, batch_size=16, show_progress_bar=False)
        rows, i = [], 0
        for pl in cands:
            rows.append([{"text": p["text"], "page": p["page"], "score": float(sc[i + j])} for j, p in enumerate(pl)])
            i += len(pl)
        data[name] = rows
        print(f"{name} 점수 계산 완료 ({time.time() - t:.0f}초)", flush=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def top_k(rows, n, k=5):
    return [[{"text": p["text"], "page": p["page"]}
             for p in sorted(r[:n], key=lambda p: -p["score"])[:k]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run07")
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 15, 20, 30, 50])
    ap.add_argument("--pick", type=int, help="홀드아웃까지 평가할 N(바텀업·탑다운으로 고른 값)")
    a = ap.parse_args()
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    data = score_all(out)
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    for n in a.ns:
        line = [f"N={n:>2}"]
        for name, fname in SETS.items():
            if name == "홀드아웃" and n != a.pick:
                continue
            items = json.loads((HERE / fname).read_text(encoding="utf-8"))
            ret = normalize_retrieved(top_k(data[name], n), t2p)
            m, _ = evaluate(items, ret, ranges)
            line.append(f"{name} MRR@5 {m['MRR@5']:.4f} Hit@1 {m['Hit@1']:.3f} Hit@5 {m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
