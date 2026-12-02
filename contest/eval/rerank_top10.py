"""run46·run48: 저장된 대회 후보(runs/<src>/cands_contest.json, 질문별 KURE 순위 상위 10개)를 다른 cross-encoder로 다시 순위 매긴다.
- 입력은 KURE 때와 같이 `[특약 > 관 > 조]` 위계 접두어 + 본문 앞 500자. 점수는 runs/<out>/scores_contest.json에 저장(대회 질문 포함, git 제외).
- b: 새 재순위기 점수 순 / c: KURE 순위와 새 순위의 RRF(1/(60+순위) 합). 둘 다 점수 뒤에 특약 이름 제한(감지된 특약 범위 먼저)을 다시 건다.
- 결과 순서를 runs/<run>/cands_contest.json으로 저장하면 rebuild_submission.py로 제출 파일을 만든다. API 호출 없음.
사용: python -m eval.rerank_top10 --src run39 --b run46 --c run48 [--reranker BAAI/bge-reranker-v2-m3]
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
from eval.fill import _load  # noqa: E402
from eval.path_index import _prefix  # noqa: E402

RRF_K = 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run39")
    ap.add_argument("--b", required=True, help="새 재순위기 단독 순위를 저장할 run")
    ap.add_argument("--c", required=True, help="KURE+새 재순위기 RRF 순위를 저장할 run")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    a = ap.parse_args()
    cands = json.loads((CONTEST / "runs" / a.src / "cands_contest.json").read_text(encoding="utf-8"))
    chunks, pos = _load()
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    score_f = CONTEST / "runs" / a.b / "scores_contest.json"
    score_f.parent.mkdir(parents=True, exist_ok=True)
    if score_f.exists():
        scores = json.loads(score_f.read_text(encoding="utf-8"))["scores"]
    else:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        ce = CrossEncoder(a.reranker, device="cuda", max_length=512)
        pairs = [(r["question"], _prefix(meta[pos[(p["text"][:500], p["page"])]], "path") + p["text"][:500]) for r in cands for p in r["cands"]]
        t0 = time.time()
        flat = []
        for b in range(0, len(pairs), 480):
            flat.extend(float(x) for x in ce.predict(pairs[b:b + 480], batch_size=16, show_progress_bar=False))
        print(f"재순위 {len(pairs)}쌍, {time.time() - t0:.0f}초", flush=True)
        scores, i = [], 0
        for r in cands:
            scores.append(flat[i:i + len(r["cands"])])
            i += len(r["cands"])
        score_f.write_text(json.dumps({"reranker": a.reranker, "src": a.src, "ids": [r["id"] for r in cands], "scores": scores}, ensure_ascii=False), encoding="utf-8")
    out_b, out_c, moved_b, moved_c = [], [], 0, 0
    for r, sc in zip(cands, scores):
        q, pl = r["question"], r["cands"]
        n = len(pl)
        rb = {j: k + 1 for k, j in enumerate(sorted(range(n), key=lambda j: -sc[j]))}
        rows_b = [{"text": p["text"], "page": p["page"], "score": sc[j]} for j, p in enumerate(pl)]
        rows_c = [{"text": p["text"], "page": p["page"], "score": 1 / (RRF_K + j + 1) + 1 / (RRF_K + rb[j])} for j, p in enumerate(pl)]
        ob = rerank_filtered(q, rows_b, n, k=n, detector=detect_fuzzy)
        oc = rerank_filtered(q, rows_c, n, k=n, detector=detect_fuzzy)
        moved_b += ob[0]["text"] != pl[0]["text"]
        moved_c += oc[0]["text"] != pl[0]["text"]
        out_b.append({"id": r["id"], "question": q, "cands": ob})
        out_c.append({"id": r["id"], "question": q, "cands": oc})
    for run, out in ((a.b, out_b), (a.c, out_c)):
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "cands_contest.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"1등이 KURE와 달라진 질문: b(단독) {moved_b}/{len(cands)}, c(RRF) {moved_c}/{len(cands)}")


if __name__ == "__main__":
    main()
