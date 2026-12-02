"""A(정답이 2~5위) 개선 실험: 재순위 점수(표준화)에서 BETA*log(1단계 순위)를 빼 1단계 검색 순서를 소량 섞는다.
재순위 점수 캐시(runs/<run>/rerank_cache.json, 후보는 1단계 순서로 저장됨)만 쓰므로 모델 재실행·외부 API 호출 없음.
사용: python -m eval.beta_sweep_offline --cache runs/run19/rerank_cache.json [--n 50] [--betas 0,0.1,0.2,0.3,0.5]
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def mix(row, n, beta):
    row = row[:n]
    raw = [p["score"] for p in row]
    m = sum(raw) / len(raw)
    sd = (sum((x - m) ** 2 for x in raw) / len(raw)) ** 0.5 or 1.0
    return [{**p, "score": (x - m) / sd - beta * math.log(j + 1)} for j, (p, x) in enumerate(zip(row, raw))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(HERE.parent / "runs" / "run19" / "rerank_cache.json"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--betas", default="0,0.1,0.2,0.3,0.5,0.8")
    a = ap.parse_args()
    data = json.loads(Path(a.cache).read_text(encoding="utf-8"))
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    sets = {name: json.loads((HERE / f).read_text(encoding="utf-8")) for name, f in SETS.items()}
    base = None
    for beta in (float(b) for b in a.betas.split(",")):
        res = {}
        for name, items in sets.items():
            ret = [rerank_filtered(it["question"], mix(r, a.n, beta), a.n, k=5, detector=detect_fuzzy)
                   for it, r in zip(items, data[name])]
            m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
            res[name] = m
        if base is None:
            base = res
        cells = []
        for name, m in res.items():
            d = m["MRR@5"] - base[name]["MRR@5"]
            cells.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}({d:+.4f})")
        print(f"BETA={beta:<4} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
