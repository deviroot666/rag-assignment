"""run82 U3: 세 번째 재순위기(Qwen3-Reranker-0.6B)를 '심판'으로 쓸 수 있는지 본다(CPU 분석, 점수는 base_rerank.py --model ... --out run82q 로 미리 계산). API 없음.
보고: 단독 순위의 MRR@5/Hit@5/Hit@1, nano·base 1위가 둘 다 틀린 문항 중 맞힌 수, 의견이 갈린 문항(한쪽만 정답)에서의 심판 정확도.
배치 v(심판): nano·base 1위가 다르면 세 번째 모델 점수가 더 높은 쪽을 1위로, 다른 쪽을 2위로. 같으면 그대로. 5위 임베딩 1위 끼우기, 중복 교체 70% + 대칭 중복 교체 70%, 확장 정리, 앞뒤 균등.
'쓸 만함' 기준: 둘 다 틀린 문항을 3개 이상 맞히거나 심판 정확도 60% 이상. 그리고 개발셋 가중 MRR@5가 배치 c보다 높을 때만 대회 파일을 만든다(--src).
사용: python -m eval.u3_third [--src run68 --run run82]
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
import eval.select5 as s5  # noqa: E402
from eval.base_rerank import contest_top, self_top  # noqa: E402
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.select5 import select5  # noqa: E402
from eval.t1_t2 import arrange  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
R58, R82 = CONTEST / "runs" / "run58", CONTEST / "runs" / "run82q"


def order_by(q, top, sc):
    rows = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(top, sc)]
    return rerank_filtered(q, rows, len(rows), k=len(rows), detector=detect_fuzzy)


def lead_v(q, top, bsc, qsc):
    """심판 배치에서 앞세울 모델: 'a'(nano) 또는 'b'(base)."""
    key = lambda p: (p["text"], p["page"])  # noqa: E731
    b1 = order_by(q, top, bsc)[0]
    if key(b1) == key(top[0]):
        return "a"
    j = next(i for i, p in enumerate(top) if key(p) == key(b1))
    return "b" if qsc[j] > qsc[0] else "a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--run", default="run82")
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    s5.SYM = 0.7
    ranges = load_clause_ranges()
    bs = json.loads((R58 / "base_scores_self.json").read_text(encoding="utf-8"))
    qs = json.loads((R82 / "base_scores_self.json").read_text(encoding="utf-8"))
    ranks, st = {}, Counter()
    for name, qi, it, top in self_top(a.k):
        q = it["question"]
        bsc = [bs[f"{name}|{qi}|{p['ci']}"] for p in top]
        qsc = [qs[f"{name}|{qi}|{p['ci']}"] for p in top]
        emb = min(top, key=lambda p: p["emb_rank"])
        e1 = {"text": emb["text"], "page": emb["page"]}
        cand = {"nano": arrange(q, top, bsc, "nano"), "base": arrange(q, top, bsc, "base"), "third": order_by(q, top, qsc),
                "c": arrange(q, top, bsc, "c"), "v": arrange(q, top, bsc, lead_v(q, top, bsc, qsc))}
        for m, od in cand.items():
            t5 = select5(q, od, "emb1", emb_top=e1)
            ranks[(m, name, it["qid"])] = next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)
        if name in DEV:
            n_ok, b_ok, t_ok = (ranks[(m, name, it["qid"])] == 1 for m in ("nano", "base", "third"))
            if not n_ok and not b_ok:
                st["nano·base 1위 둘 다 오답"] += 1
                st["  그중 세 번째 모델 1위가 정답"] += t_ok
            if n_ok != b_ok:
                st["의견이 갈린 문항(한쪽만 정답)"] += 1
                st["  심판이 정답 쪽을 고름"] += (lead_v(q, top, bsc, qsc) == "b") == b_ok
    names = sorted({k[1] for k in ranks})

    def met(m, sets):
        ks = [k for k in ranks if k[0] == m and k[1] in sets]
        return (sum(1 / ranks[k] if ranks[k] else 0 for k in ks) / len(ks), sum(ranks[k] is not None for k in ks) / len(ks), sum(ranks[k] == 1 for k in ks) / len(ks))
    print("자체 셋 MRR@5/Hit@5/Hit@1 (nano 상위 20개 기준, 5위 임베딩 1위 끼우기 + 대칭 중복 교체 포함)")
    dev = {}
    for m, label in (("nano", "nano"), ("base", "base"), ("third", "세 번째 모델 단독"), ("c", "배치 c(점수 차이)"), ("v", "배치 v(세 번째 모델이 심판)")):
        dev[m] = met(m, DEV)
        c = Counter("6+" if ranks[k] is None else ranks[k] for k in ranks if k[0] == m and k[1] == "synth")
        print(f" {label}: " + " | ".join(f"{n} {met(m, [n])[0]:.4f}/{met(m, [n])[1]:.3f}/{met(m, [n])[2]:.3f}" for n in names)
              + f" | 개발셋 가중 {dev[m][0]:.4f} (Hit@1 {dev[m][2]:.3f}) | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}")
    print(" ", dict(st))
    both_wrong_fixed = st["  그중 세 번째 모델 1위가 정답"]
    acc = st["  심판이 정답 쪽을 고름"] / max(1, st["의견이 갈린 문항(한쪽만 정답)"])
    useful = both_wrong_fixed >= 3 or acc >= 0.6
    better = dev["v"][0] > dev["c"][0]
    print(f" 쓸 만함 기준: 둘 다 틀린 문항 중 맞힌 수 {both_wrong_fixed}(3 이상?) / 심판 정확도 {acc:.2f}(0.60 이상?) → {'충족' if useful else '미달'} | 배치 v가 c보다 높은가: {better}")
    (R82 / "u3_result.json").write_text(json.dumps({"useful": bool(useful), "better": bool(better), "acc": acc, "both_wrong_fixed": both_wrong_fixed, "dev_v": dev["v"][0], "dev_c": dev["c"][0]}), encoding="utf-8")
    if a.src and useful and better:
        bc = json.loads((R58 / "scores_contest.json").read_text(encoding="utf-8"))
        qc = json.loads((R82 / "scores_contest.json").read_text(encoding="utf-8"))
        out, nb = [], 0
        for r, top, e1 in contest_top(a.src, a.k):
            bsc = [bc[f"{r['id']}|{p['ci']}"] for p in top]
            qsc = [qc[f"{r['id']}|{p['ci']}"] for p in top]
            lead = lead_v(r["question"], top, bsc, qsc)
            nb += lead == "b"
            t5 = select5(r["question"], arrange(r["question"], top, bsc, lead), "emb1", emb_top={"text": e1["text"], "page": e1["page"]})
            out.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in t5]})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | base 쪽을 1위로 둔 문항 {nb}/250")
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
