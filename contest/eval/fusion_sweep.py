"""run08: 재순위 점수 + 벡터 검색 순위를 섞는다(오프라인). run07이 저장한 재순위 점수(runs/run07/rerank_cache.json)만 쓰므로 모델을 다시 돌리지 않는다.
- 후보는 벡터 검색 순서 앞 N개, 최종 점수 = 재순위 RRF 항 + a * 벡터 순위 RRF 항 (1/(k+순위))
- 조합 수가 많아 바텀업·탑다운에 과적합될 수 있으므로, 조합은 바텀업+탑다운으로만 고르고 홀드아웃은 고른 조합에만 본다.
사용: python eval/fusion_sweep.py [--pick N a k]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.run_all import SETS  # noqa: E402


def fuse(rows, n, a, k, k_dense=None):
    out = []
    for r in rows:
        cand = r[:n]
        by_rerank = sorted(range(len(cand)), key=lambda i: -cand[i]["score"])
        rr = {i: pos for pos, i in enumerate(by_rerank)}
        sc = {i: 1.0 / (k + rr[i] + 1) + a * 1.0 / ((k_dense or k) + i + 1) for i in range(len(cand))}
        top = sorted(sc, key=lambda i: -sc[i])[:5]
        out.append([{"text": cand[i]["text"], "page": cand[i]["page"]} for i in top])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="run07")
    ap.add_argument("--pick", nargs=3, type=float, metavar=("N", "A", "K"))
    a = ap.parse_args()
    data = json.loads((HERE.parent / "runs" / a.cache / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    items = {nm: json.loads((HERE / f).read_text(encoding="utf-8")) for nm, f in SETS.items()}

    def score(name, n, aa, k):
        ret = normalize_retrieved(fuse(data[name], n, aa, k), t2p)
        return evaluate(items[name], ret, ranges)[0]

    if a.pick:
        n, aa, k = int(a.pick[0]), a.pick[1], a.pick[2]
        for nm in SETS:
            m = score(nm, n, aa, k)
            print(f"N={n} a={aa} k={k:g} | {nm} MRR@5 {m['MRR@5']:.4f} Hit@1 {m['Hit@1']:.3f} Hit@5 {m['Hit@5']:.3f}")
        return
    rows = []
    for n, aa, k in itertools.product([30, 50], [0, 0.25, 0.5, 1.0, 2.0], [5, 20, 60]):
        mb, mt = score("바텀업", n, aa, k), score("탑다운", n, aa, k)
        rows.append((n, aa, k, mb["MRR@5"], mt["MRR@5"]))
    rows.sort(key=lambda r: -(r[3] * 80 + r[4] * 25))
    print("조합 수:", len(rows), "(정렬 기준: 바텀업·탑다운 문항 수 가중 평균 MRR@5)")
    for n, aa, k, b, t in rows[:12]:
        print(f"N={n} a={aa} k={k:g} | 바텀업 {b:.4f} ({b - 0.8281:+.4f}) | 탑다운 {t:.4f} ({t - 0.8900:+.4f})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
