"""run68 S1: 임베딩 검색을 건너뛰고 대회 질문 250개 × 청크 772개 전부를 KURE-nano로 채점한다. API 호출 없음.
- 재순위 입력: `[특약 > 관 > 조]` 위계 접두어 + 본문(확장 기호 정리판)
- 점수는 문항 단위로 runs/<run>/full_scores.jsonl에 이어 쓴다(중간에 끊겨도 다시 실행하면 남은 문항만 계산). 대회 질문 id만 저장하고 질문 원문은 넣지 않는다.
- build: 점수순 + 특약 이름 제한(감지된 특약 범위 먼저) → 상위 20개 → 중복 교체 70% + 확장 정리 + 앞뒤 균등 → runs/<run>/submission_<run>.json
  run54(후보 300개)와 비교해 1위·상위 5개가 바뀐 문항 수, 새로 들어온 청크의 임베딩 순위 분포를 낸다.
사용: python -m eval.full_rerank score --run run68   /   python -m eval.full_rerank build --run run68
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.fill import _load, clean_ext, fill  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.make_submission import TEMPLATE  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402


def load_scores(f):
    done = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                    done[d["id"]] = d["scores"]
                except Exception:
                    pass  # 끊기면서 덜 쓰인 마지막 줄은 버린다
    return done


def top5_orig(q, cands, pos):
    """select5와 같은 규칙으로 고른 5개의 원문 청크 위치."""
    kept, orig = [], []
    for p in cands:
        f = fill("", p, "both", None, "ext")
        own = clean_ext(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= 0.7 - 1e-12 for k in kept):
            continue
        kept.append(f)
        orig.append(pos[(p["text"][:500], p["page"])])
        if len(kept) == 5:
            break
    return orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "build"])
    ap.add_argument("--run", default="run68")
    ap.add_argument("--cmp", default="run54")
    a = ap.parse_args()
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    f = out / "full_scores.jsonl"
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    chunks, pos = _load()
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    if a.mode == "score":
        done = load_scores(f)
        todo = [r for r in tpl if r["id"] not in done]
        print(f"남은 문항 {len(todo)}/{len(tpl)} (문항당 {len(chunks)}쌍)", flush=True)
        if not todo:
            return
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
        docs = [_prefix(m, "path") + clean_ext(c["text"][:500]).strip() for c, m in zip(chunks, meta)]
        t0 = time.time()
        with open(f, "a", encoding="utf-8") as w:
            for n, r in enumerate(todo, 1):
                sc = ce.predict([(r["question"], d) for d in docs], batch_size=16, show_progress_bar=False)
                w.write(json.dumps({"id": r["id"], "scores": [round(float(x), 4) for x in sc]}) + "\n")
                w.flush()
                if n % 10 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {n}/{len(todo)} ({el:.0f}초, 남은 예상 {el / n * (len(todo) - n) / 60:.0f}분)", flush=True)
        print("SCORE DONE", flush=True)
        return
    done = load_scores(f)
    assert len(done) == len(tpl), f"점수가 덜 계산됨: {len(done)}/{len(tpl)}"
    cmp = {r["id"]: r for r in json.loads((CONTEST / "runs" / a.cmp / "scores_contest.json").read_text(encoding="utf-8"))}
    results, full_sc = [], []
    st = Counter()
    emb_new = []
    for r in tpl:
        q, sc = r["question"], done[r["id"]]
        rows = [{"text": c["text"][:500], "page": c["page"], "score": s} for c, s in zip(chunks, sc)]
        od = rerank_filtered(q, rows, len(rows), k=20, detector=detect_fuzzy)
        top = select5(q, od, "base")
        results.append({"id": r["id"], "question": q, "contexts": [p["text"][:500] for p in top]})
        emb = {c["ci"]: min(c["ranks"]) for c in cmp[r["id"]]["cands"]}
        full_sc.append({"id": r["id"], "question": q, "cands": [{"ci": i, "page": c["page"], "ranks": [emb.get(i, 999)], "score": s} for i, (c, s) in enumerate(zip(chunks, sc))]})
        # run54와 비교
        crow = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"]} for c in cmp[r["id"]]["cands"]]
        old = top5_orig(q, rerank_filtered(q, crow, len(crow), k=20, detector=detect_fuzzy), pos)
        cur = top5_orig(q, od, pos)
        st["1위가 바뀐 문항"] += cur[0] != old[0]
        st["상위 5개 구성이 바뀐 문항"] += set(cur) != set(old)
        for ci in cur:
            if ci not in old:
                e = emb.get(ci)
                emb_new.append("300위 밖" if e is None else "1~100위" if e <= 100 else "101~300위")
    path = out / f"submission_{a.run}.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "scores_contest.json").write_text(json.dumps(full_sc, ensure_ascii=False), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) → {path}")
    print(f"{a.cmp} 대비: {dict(st)} | 새로 들어온 청크 {len(emb_new)}개의 임베딩 순위: {dict(Counter(emb_new))}")
    print("BUILD DONE", flush=True)


if __name__ == "__main__":
    main()
