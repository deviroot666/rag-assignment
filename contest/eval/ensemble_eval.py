"""run33: 재순위기 앙상블 채점(오프라인). 같은 후보 50개에 대한 두 재순위 점수 캐시를 질문별 표준화(z-score) 후 가중 평균한다.
  점수 = (1-w) * z(KURE) + w * z(bge-reranker-v2-m3), 접두어는 둘 다 재순위 입력에 붙인 값(run20 / run33_bge).
사용: python eval/ensemble_eval.py [--a run20] [--b run33_bge] [--ws 0 0.25 0.5 0.75 1]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def z(rows):
    raw = [p["score"] for p in rows]
    m = sum(raw) / len(raw)
    sd = (sum((x - m) ** 2 for x in raw) / len(raw)) ** 0.5 or 1.0
    return [(x - m) / sd for x in raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="run20")
    ap.add_argument("--b", default="run33_bge")
    ap.add_argument("--ws", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    a = ap.parse_args()
    da = json.loads((CONTEST / "runs" / a.a / "rerank_cache.json").read_text(encoding="utf-8"))
    db = json.loads((CONTEST / "runs" / a.b / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}
    for w in a.ws:
        line, mrrs = [f"w(bge)={w}"], []
        for name, items in sets.items():
            ret = []
            for it, ra, rb in zip(items, da[name], db[name]):
                za, zb = z(ra), z(rb)
                row = [{"text": p["text"], "page": p["page"], "score": (1 - w) * x + w * y} for p, x, y in zip(ra, za, zb)]
                ret.append(rerank_filtered(it["question"], row, len(row), detector=detect_fuzzy))
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            mrrs.append(m["MRR@5"])
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), f"| 평균 {sum(mrrs) / len(mrrs):.4f}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
