"""run54~57: 5개 고르는 방식(base / diverse / emb1 / both)을 자체 셋에서 채점하고(run35 캐시, N=100), 대회 점수 파일로 제출 파일을 만든다. API·GPU 없음.
자체 셋: synth는 기호 제거 정답. 지표 MRR@5 / Hit@5 / Hit@1.
사용: python -m eval.select_exp [--contest run54]   (--contest가 있으면 runs/<run>/scores_contest.json으로 run54~57 제출 파일 생성)
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402
from eval.select5 import select5  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
MODES = [("base", "run54 점수순"), ("diverse", "run55 구간 다양화"), ("emb1", "run56 임베딩 1위 끼우기"), ("both", "run57 둘 다")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contest")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
    ranks = {}
    print("자체 셋(KURE N=100 순위) MRR@5/Hit@5/Hit@1")
    for mode, label in MODES:
        line, tot = [label], [0.0, 0]
        for name, items in sets.items():
            ret = []
            for it, rows in zip(items, data[name]):
                od = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
                e1 = min(rows, key=lambda p: p["emb_rank"])
                top = select5(it["question"], od, mode, emb_top={"text": e1["text"], "page": e1["page"]})
                ret.append(top)
                ranks[(mode, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
            if name in DEV:
                tot[0] += m["MRR@5"] * len(items)
                tot[1] += len(items)
        c = Counter("6+" if ranks[(mode, "synth", it["qid"])] is None else ranks[(mode, "synth", it["qid"])] for it in sets["synth"])
        extra = ""
        if mode != "base":
            dev = [(n, it["qid"]) for n in DEV for it in sets[n]]
            b = lambda x: ranks[("base", *x)]  # noqa: E731
            r = lambda x: ranks[(mode, *x)]  # noqa: E731
            extra = (f" | 점수순 대비(개발셋) 정답→오답 {sum(b(x) is not None and r(x) is None for x in dev)}, 순위 하락 {sum(b(x) is not None and (r(x) is None or r(x) > b(x)) for x in dev)},"
                     f" 순위 상승 {sum(r(x) is not None and (b(x) is None or r(x) < b(x)) for x in dev)}")
        print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra, flush=True)
    if a.contest:
        chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
        sc = json.loads((CONTEST / "runs" / a.contest / "scores_contest.json").read_text(encoding="utf-8"))
        outs = {m: [] for m, _ in MODES}
        for r in sc:
            q = r["question"]
            rows = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"], "emb": min(c["ranks"])} for c in r["cands"]]
            od = rerank_filtered(q, rows, len(rows), k=20, detector=detect_fuzzy)
            e1 = min(rows, key=lambda p: p["emb"])
            for m, _ in MODES:
                top = select5(q, od, m, emb_top={"text": e1["text"], "page": e1["page"]})
                outs[m].append({"id": r["id"], "question": q, "contexts": [p["text"][:500] for p in top]})
        base = outs["base"]
        for (m, label), run in zip(MODES, ("run54", "run55", "run56", "run57")):
            d = CONTEST / "runs" / run
            d.mkdir(parents=True, exist_ok=True)
            path = d / "submission.json"
            path.write_text(json.dumps({"results": outs[m]}, ensure_ascii=False, indent=2), encoding="utf-8")
            errs, size = check_format(path)
            diff = sum(x != y for r1, r2 in zip(base, outs[m]) for x, y in zip(r1["contexts"], r2["contexts"]))
            qd = sum(r1["contexts"] != r2["contexts"] for r1, r2 in zip(base, outs[m]))
            print(f"{run} ({label}) 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run54와 다른 passage {diff}/1250, 문항 {qd}/250")


if __name__ == "__main__":
    main()
