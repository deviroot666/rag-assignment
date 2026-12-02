"""run73·75 T1/T2: KURE-nano와 KURE-Reranker-base의 1위를 '고르는 방식'으로 합친다(CPU, 저장된 점수만 사용, API 없음).
T1: 자체 셋에서 두 모델의 1위가 다른 문항 분류와 '항상 맞는 쪽을 고른다'는 가정의 상한.
T2: 자리 배치 비교 — 모두 중복 교체 70% + 확장 정리 + 앞뒤 균등 + 5위에 임베딩 1위 끼우기.
  nano : nano 순서 그대로 (run56 방식, 기준)      base : base 순서 그대로
  a    : 1위 nano 1위, 2위 base 1위(다를 때), 이후 nano 순서
  b    : 1위 base 1위, 2위 nano 1위(다를 때), 이후 base 순서
  c    : 모델 안에서 표준화한 1·2위 점수 차이가 더 큰 모델의 1위를 1위로, 다른 모델의 1위를 2위로, 이후 앞선 모델의 순서
설정 선택은 홀드아웃을 뺀 4개 셋(개발셋 가중 MRR@5)으로만 한다. synth는 기호 제거 정답.
사용: python -m eval.t1_t2 [--src run54 --run run73]   (--src가 있으면 runs/<src>/scores_contest.json 순위로 제출 파일 생성)
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.base_rerank import OUT, contest_top, self_top  # noqa: E402
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.select5 import select5  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
MODES = ["nano", "base", "a", "b", "c"]


def zgap(scores):
    """모델 안에서 표준화한 1·2위 점수 차이."""
    s = sorted(scores, reverse=True)
    sd = statistics.pstdev(scores) or 1.0
    return (s[0] - s[1]) / sd


def arrange(q, top, base_sc, mode):
    """top: nano 순서(특약 제한 적용) 후보, base_sc: 같은 순서의 base 점수 → 배치된 후보 목록."""
    n = len(top)
    rows = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(top, base_sc)]
    b_order = rerank_filtered(q, rows, n, k=n, detector=detect_fuzzy)
    n_order = [{"text": p["text"], "page": p["page"]} for p in top]
    key = lambda p: (p["text"], p["page"])  # noqa: E731
    if mode == "nano":
        return n_order
    if mode == "base":
        return b_order
    if mode == "c":
        lead_nano = zgap([p["score"] for p in top]) >= zgap(base_sc)
        mode = "a" if lead_nano else "b"
    first, second = (n_order, b_order) if mode == "a" else (b_order, n_order)
    out = [first[0]]
    if key(second[0]) != key(first[0]):
        out.append(second[0])
    seen = {key(p) for p in out}
    return out + [p for p in first if key(p) not in seen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--run", default="run73")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--sym", type=float, help="채운 passage끼리 이 비율 이상 겹치면 건너뜀(대칭 중복 교체, run76)")
    ap.add_argument("--mode", help="대회 파일에 쓸 배치를 직접 지정(없으면 개발셋에서 가장 좋은 a/b/c)")
    a = ap.parse_args()
    if a.sym is not None:
        import eval.select5 as s5
        s5.SYM = a.sym
    ranges = load_clause_ranges()
    store = json.loads((OUT / "base_scores_self.json").read_text(encoding="utf-8"))
    ranks, n_by = {}, Counter()
    t1 = Counter()
    for name, qi, it, top in self_top(a.k):
        sc = [store[f"{name}|{qi}|{p['ci']}"] for p in top]
        emb = min(top, key=lambda p: p["emb_rank"])
        e1 = {"text": emb["text"], "page": emb["page"]}
        n_by[name] += 1
        for m in MODES:
            t5 = select5(it["question"], arrange(it["question"], top, sc, m), "emb1", emb_top=e1)
            ranks[(m, name, it["qid"])] = next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)
        # T1: 원문 청크 기준 1위 비교(채움 전 청크가 아니라 제출 본문으로 정답 여부를 본다)
        n1 = arrange(it["question"], top, sc, "nano")[0]
        b1 = arrange(it["question"], top, sc, "base")[0]
        nok = ranks[("nano", name, it["qid"])] == 1
        bok = ranks[("base", name, it["qid"])] == 1
        grp = "개발셋" if name in DEV else "홀드아웃"
        if (n1["text"], n1["page"]) == (b1["text"], b1["page"]):
            t1[(grp, "같음")] += 1
            t1[(grp, "같음·정답")] += nok
        else:
            t1[(grp, "다름")] += 1
            t1[(grp, "다름: " + ("둘 다 정답" if nok and bok else "nano만 정답" if nok else "base만 정답" if bok else "둘 다 오답"))] += 1
    print("## T1 nano 대 base (자체 셋, nano 상위 20개 기준)")
    for grp in ("개발셋", "홀드아웃"):
        same, diff = t1[(grp, "같음")], t1[(grp, "다름")]
        print(f" {grp}: 1위가 같은 문항 {same} (1위 정답률 {t1[(grp, '같음·정답')] / max(1, same):.3f}) | 1위가 다른 문항 {diff}: "
              + ", ".join(f"{k} {t1[(grp, '다름: ' + k)]}" for k in ("nano만 정답", "base만 정답", "둘 다 정답", "둘 다 오답")))
    sets = {}
    for (m, name, qid), r in ranks.items():
        sets.setdefault(name, set()).add(qid)

    def metrics(fn, names):
        rr = h1 = h5 = n = 0
        for name in names:
            for qid in sets[name]:
                r = fn(name, qid)
                rr += 1 / r if r else 0
                h1 += r == 1
                h5 += r is not None
                n += 1
        return rr / n, h5 / n, h1 / n
    best = lambda name, qid: min((ranks[(m, name, qid)] for m in ("nano", "base") if ranks[(m, name, qid)]), default=None)  # noqa: E731
    up = metrics(best, DEV)
    print(f" '둘 중 맞는 쪽을 항상 고른다'는 상한(개발셋): MRR@5 {up[0]:.4f} / Hit@5 {up[1]:.3f} / Hit@1 {up[2]:.3f} | 전체 5셋: MRR@5 {metrics(best, list(sets))[0]:.4f} / Hit@1 {metrics(best, list(sets))[2]:.3f}")
    print("\n## T2 자리 배치 (MRR@5/Hit@5/Hit@1, 모두 5위에 임베딩 1위 끼우기 포함)")
    dev_score = {}
    for m in MODES:
        line = [m]
        for name in list(n_by):
            x = metrics(lambda nm, qid, m=m: ranks[(m, nm, qid)], [name])
            line.append(f"{name} {x[0]:.4f}/{x[1]:.3f}/{x[2]:.3f}")
        d = metrics(lambda nm, qid, m=m: ranks[(m, nm, qid)], DEV)
        dev_score[m] = d[0]
        c = Counter("6+" if ranks[(m, "synth", qid)] is None else ranks[(m, "synth", qid)] for qid in sets["synth"])
        extra = ""
        if m != "nano":
            dev = [(nm, qid) for nm in DEV for qid in sets[nm]]
            b_ = lambda x: ranks[("nano", *x)]  # noqa: E731
            r_ = lambda x, m=m: ranks[(m, *x)]  # noqa: E731
            extra = (f" | nano 대비 정답→오답 {sum(b_(x) is not None and r_(x) is None for x in dev)}, 순위 하락 {sum(b_(x) is not None and (r_(x) is None or r_(x) > b_(x)) for x in dev)},"
                     f" 순위 상승 {sum(r_(x) is not None and (b_(x) is None or r_(x) < b_(x)) for x in dev)}")
        print(" | ".join(line) + f" | 개발셋 가중 {d[0]:.4f} (Hit@5 {d[1]:.3f}, Hit@1 {d[2]:.3f}) | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra)
    pick = a.mode or max(("a", "b", "c"), key=lambda m: dev_score[m])
    print(f"\n개발셋 가중 MRR@5가 가장 높은 배치: {pick} ({dev_score[pick]:.4f}) | nano {dev_score['nano']:.4f}, base {dev_score['base']:.4f}")
    (OUT / "t2_pick.json").write_text(json.dumps({"pick": pick, "dev": dev_score}), encoding="utf-8")
    if a.src:
        cstore = json.loads((OUT / "scores_contest.json").read_text(encoding="utf-8"))
        outs = {m: [] for m in ("nano", pick)}
        diff1 = 0
        for r, top, e1 in contest_top(a.src, a.k):
            sc = [cstore[f"{r['id']}|{p['ci']}"] for p in top]
            et = {"text": e1["text"], "page": e1["page"]}
            n1 = arrange(r["question"], top, sc, "nano")[0]
            b1 = arrange(r["question"], top, sc, "base")[0]
            diff1 += (n1["text"], n1["page"]) != (b1["text"], b1["page"])
            for m in outs:
                t5 = select5(r["question"], arrange(r["question"], top, sc, m), "emb1", emb_top=et)
                outs[m].append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in t5]})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        path.write_text(json.dumps({"results": outs[pick]}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        ch = sum(x != y for r1, r2 in zip(outs["nano"], outs[pick]) for x, y in zip(r1["contexts"], r2["contexts"]))
        print(f"{a.run} (배치 {pick}, 순위 {a.src}) 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 대회 질문 중 nano·base 1위가 다른 문항 {diff1}/250"
              f" | nano 순서(run56 방식) 대비 달라진 passage {ch}/1250, 1위가 달라진 문항 {sum(r1['contexts'][0] != r2['contexts'][0] for r1, r2 in zip(outs['nano'], outs[pick]))}")
        send = CONTEST / "runs" / "_send"
        send.mkdir(exist_ok=True)
        (send / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
