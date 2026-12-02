"""자체 셋 후보 100개(run35)에 대한 bge-reranker-v2-m3 점수(위계 접두어 포함)를 채운다.
이미 있는 점수(run33_bge: 임베딩 상위 50개)는 다시 계산하지 않고, 없는 후보만 GPU로 계산해 runs/run49_bge/bge_scores.json에 {세트: [{ci: 점수}]}로 저장한다.
--top K를 주면 KURE 순위(특약 제한 후) 상위 K개 안에서 빠진 것만 먼저 계산한다(대회 상위 10개 재순위와 같은 조건을 빨리 보기 위함). API 호출 없음.
사용: python -m eval.bge_extend [--top 10]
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
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int)
    a = ap.parse_args()
    out = CONTEST / "runs" / "run49_bge"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "bge_scores.json"
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    sets = {n: json.loads((HERE / fn).read_text(encoding="utf-8")) for n, fn in SETS.items()}
    if f.exists():
        store = json.loads(f.read_text(encoding="utf-8"))
    else:
        old = json.loads((CONTEST / "runs/run33_bge/rerank_cache.json").read_text(encoding="utf-8"))
        store = {}
        for name in SETS:
            store[name] = []
            for rows, orow in zip(data[name], old[name]):
                have = {(p["text"], p["page"]): p["score"] for p in orow}
                store[name].append({str(p["ci"]): have[(p["text"], p["page"])] for p in rows if (p["text"], p["page"]) in have})
    jobs = []
    for name, items in sets.items():
        for qi, (it, rows) in enumerate(zip(items, data[name])):
            target = rows
            if a.top:
                keep = {(p["text"], p["page"]) for p in rerank_filtered(it["question"], rows, len(rows), k=a.top, detector=detect_fuzzy)}
                target = [p for p in rows if (p["text"], p["page"]) in keep]
            for p in target:
                if str(p["ci"]) not in store[name][qi]:
                    jobs.append((name, qi, p["ci"], it["question"], _prefix(meta[p["ci"]], "path") + p["text"]))
    print(f"계산할 쌍 {len(jobs)}개", flush=True)
    if jobs:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512)
        t0 = time.time()
        for b in range(0, len(jobs), 960):
            part = jobs[b:b + 960]
            sc = ce.predict([(j[3], j[4]) for j in part], batch_size=16, show_progress_bar=False)
            for j, x in zip(part, sc):
                store[j[0]][j[1]][str(j[2])] = float(x)
            f.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
            print(f"  {min(b + 960, len(jobs))}/{len(jobs)} ({time.time() - t0:.0f}초)", flush=True)
    f.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    print("저장:", f)


if __name__ == "__main__":
    main()
