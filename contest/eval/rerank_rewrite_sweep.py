"""run11 2단계: 후보를 '원문+재작성' 이어붙임 검색 Top-N으로 뽑고, 재순위 입력 질문을 바꿔가며 채점한다.
  orig: 원문 질문으로 재순위 / rw: 재작성문으로 재순위 / sum: 두 점수 합
점수는 runs/<run>/pair_cache.json(질문 -> {본문: [원문 점수, 재작성 점수]})에 세트마다 저장한다.
기준(run02, 원문 후보 30 + 원문 재순위)은 runs.md의 값을 쓴다.
사용: python eval/rerank_rewrite_sweep.py --run run11 [--n 30]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["EMBED_VARIANT"] = "plain"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import path_index  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402

ORDER = {"탑다운2": "eval_set_topdown2.json", "탑다운": "eval_set_topdown.json", "바텀업": "eval_set.json", "홀드아웃": "eval_set_holdout.json"}
BASE = {"바텀업": 0.8281, "탑다운": 0.8900, "홀드아웃": 0.8389, "탑다운2": 0.8583}  # run02 MRR@5


def report(name, items, rows, mode, ranges, t2p):
    ret = []
    for r in rows:
        key = {"orig": lambda p: p[0], "rw": lambda p: p[1], "sum": lambda p: p[0] + p[1]}[mode]
        top = sorted(r, key=lambda p: -key(p["s"]))[:5]
        ret.append([{"text": p["text"], "page": p["page"]} for p in top])
    m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run11")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cache_f = out / "pair_cache.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    rw = json.loads((out / "rewrites.json").read_text(encoding="utf-8"))
    ranges, t2p, ce = load_clause_ranges(), load_text_to_page(), None
    for name, fname in ORDER.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        qs = [i["question"] for i in items]
        t = time.time()
        cands = path_index.search_many([q + " " + rw[q] for q in qs], k=a.n)
        rows = []
        for q, pl in zip(qs, cands):
            c = cache.setdefault(q, {})
            todo = [p for p in pl if p["text"] not in c]
            if todo:
                ce = ce or _model()
                sc = ce.predict([(x, p["text"]) for p in todo for x in (q, rw[q])], batch_size=16, show_progress_bar=False)
                for j, p in enumerate(todo):
                    c[p["text"]] = [float(sc[2 * j]), float(sc[2 * j + 1])]
            rows.append([{"text": p["text"], "page": p["page"], "s": c[p["text"]]} for p in pl])
        cache_f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        line = [f"{name} ({time.time() - t:.0f}초) run02 {BASE[name]:.4f}"]
        for mode in ("orig", "rw", "sum"):
            m = report(name, items, rows, mode, ranges, t2p)
            line.append(f"{mode} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
