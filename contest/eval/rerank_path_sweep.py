"""run10: 위계(특약 > 관 > 조) 임베딩으로 뽑은 후보 N개를 bge-reranker-v2-m3로 재순위한다.
재순위 점수를 runs/<run>/rerank_cache.json에 저장하므로, 특약 이름 제한(run09, clause_filter)도 모델 재실행 없이 채점한다.
홀드아웃은 --pick 으로 고른 변형에 대해서만 점수를 출력한다.
사용: EMBED_VARIANT=path python eval/rerank_path_sweep.py --run run10 [--n 30] [--pick plain|filter]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("EMBED_VARIANT", "path")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import path_index  # noqa: E402
from eval.clause_filter import rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402
from eval.run_all import SETS  # noqa: E402

ALL_SETS = {**SETS, "탑다운2": "eval_set_topdown2.json"}


def score_all(run_dir, n):
    cache = run_dir / "rerank_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    ce = _model()
    data = {}
    for name, fname in ALL_SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        qs = [i["question"] for i in items]
        t = time.time()
        cands = path_index.search_many(qs, k=n)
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


def top5_plain(row, n):
    return [{"text": p["text"], "page": p["page"]} for p in sorted(row[:n], key=lambda p: -p["score"])[:5]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run10")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--pick", choices=["plain", "filter"])
    a = ap.parse_args()
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    data = score_all(out, a.n)
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    for label in ("plain", "filter"):
        line = [f"{a.run} {label} N={a.n}"]
        for name, fname in ALL_SETS.items():
            if name == "홀드아웃" and a.pick != label:
                continue
            items = json.loads((HERE / fname).read_text(encoding="utf-8"))
            if label == "plain":
                ret = [top5_plain(r, a.n) for r in data[name]]
            else:
                ret = [rerank_filtered(it["question"], r, a.n) for it, r in zip(items, data[name])]
            m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
