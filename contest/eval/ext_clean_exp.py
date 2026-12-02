"""run53 A: 확장 기호 정리 측정과 채점(API·GPU 없음).
1) 전체 청크(772개)와 run45 제출 passage(1,250개)에서 항목별 글자 비율과 포함 passage 수
2) run52 순위(run39 후보 + 중복 교체 70%)에 기본 정리 / 확장 정리를 적용한 자체 셋 점수(MRR@5 / Hit@5 / Hit@1)
   정답에도 같은 정리를 적용한 판(측정 보정)으로 함께 채점한다. 정답에 태그·기호가 있으면 본문만 정리했을 때 일치가 깎이기 때문이다.
3) 정리 전후 예시 5개, 확보된 평균 글자 수
사용: python -m eval.ext_clean_exp
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import EXT_PATTERNS, _load, build_top5, clean_ext, clean_text  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]


def measure(label, texts):
    total = sum(len(t) for t in texts)
    print(f"\n[{label}] {len(texts)}개, 총 {total:,}자")
    allc = 0
    for name, pat in EXT_PATTERNS:
        chars = sum(sum(len(m.group()) for m in pat.finditer(t)) for t in texts)
        n = sum(bool(pat.search(t)) for t in texts)
        allc += chars
        print(f"  {name:22} {chars:6,}자 ({chars / total:.2%}) | 포함 {n}개 ({n / len(texts):.1%})")
    for name, tok in (("<br>", "<br>"), ("세로줄", "|")):
        chars = sum(t.count(tok) * len(tok) for t in texts)
        n = sum(tok in t for t in texts)
        print(f"  (기본 정리 항목) {name:10} {chars:6,}자 ({chars / total:.2%}) | 포함 {n}개 ({n / len(texts):.1%})")
    ws = sum(len(t) - len(" ".join(t.split())) for t in texts)
    print(f"  (기본 정리 항목) 연속 공백·줄바꿈 {ws:,}자 ({ws / total:.2%})")
    print(f"  확장 항목 합계 {allc:,}자 ({allc / total:.2%}) | 기본 정리 후 평균 {statistics.mean(len(clean_text(t).strip()) for t in texts):.0f}자 → 확장 정리 후 {statistics.mean(len(clean_ext(t).strip()) for t in texts):.0f}자")


def main():
    chunks, _ = _load()
    measure("전체 청크", [c["text"] for c in chunks])
    sub45 = json.loads((CONTEST / "runs/run45/submission.json").read_text(encoding="utf-8"))["results"]
    measure("run45 제출 passage", [c for r in sub45 for c in r["contexts"]])
    cands = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
    raw_top = [p["text"] for r in cands for p in r["cands"][:5]]
    measure("run39 상위 5개 원문 청크(정리 전)", raw_top)

    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}
    print("\n자체 셋 (run52 순위 = KURE N=100 + 중복 교체 70%, 앞뒤 균등) MRR@5/Hit@5/Hit@1")
    ranks = {}
    for glabel, gfn in (("정답 원본", lambda t: t), ("정답 기본 정리(<br>,|)", lambda t: clean_text(t).strip()), ("정답 확장 정리", lambda t: clean_ext(t).strip())):
        for plabel, pclean in (("본문 기본 정리(run52)", True), ("본문 확장 정리(run53)", "ext")):
            line, tot, lens = [f"{glabel} / {plabel}"], [0.0, 0], []
            for name, items in sets.items():
                gold = [{**it, "gold_text": gfn(it["gold_text"])} for it in items]
                ret = []
                for it, rows in zip(gold, data[name]):
                    od = rerank_filtered(it["question"], rows, len(rows), k=10, detector=detect_fuzzy)
                    top, _ = build_top5(it["question"], od, "both", pclean, 0.7)
                    ret.append(top)
                    ranks[(glabel, plabel, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
                    lens += [len(p["text"]) for p in top]
                m, _ = evaluate(gold, normalize_retrieved(ret, {}), ranges)
                line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
                if name in DEV:
                    tot[0] += m["MRR@5"] * len(items)
                    tot[1] += len(items)
            c = Counter("6+" if ranks[(glabel, plabel, "synth", it["qid"])] is None else ranks[(glabel, plabel, "synth", it["qid"])] for it in sets["synth"])
            print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위 {[c[2], c[3], c[4], c[5], c['6+']]}")
        dev = [(n, it["qid"]) for n in DEV for it in sets[n]]
        a_, b_ = "본문 기본 정리(run52)", "본문 확장 정리(run53)"
        lost = [x for x in dev if ranks[(glabel, a_, *x)] is not None and ranks[(glabel, b_, *x)] is None]
        worse = [x for x in dev if ranks[(glabel, a_, *x)] is not None and (ranks[(glabel, b_, *x)] is None or ranks[(glabel, b_, *x)] > ranks[(glabel, a_, *x)])]
        better = [x for x in dev if ranks[(glabel, b_, *x)] is not None and (ranks[(glabel, a_, *x)] is None or ranks[(glabel, b_, *x)] < ranks[(glabel, a_, *x)])]
        print(f"   → run52 대비 run53(개발셋): 정답→오답 {len(lost)}, 순위 하락 {len(worse)} {[x[1] for x in worse][:8]}, 순위 상승 {len(better)} {[x[1] for x in better][:8]}")
    for n in SETS:
        g = sum(clean_ext(it["gold_text"]).strip() != clean_text(it["gold_text"]).strip() for it in sets[n])
        print(f"   정답이 확장 정리로 바뀌는 문항 {n}: {g}/{len(sets[n])}")

    print("\n대회 파일 길이와 예시")
    out52, out53 = [], []
    for r in cands:
        a, _ = build_top5(r["question"], r["cands"], "both", True, 0.7)
        b, _ = build_top5(r["question"], r["cands"], "both", "ext", 0.7)
        out52 += [p["text"] for p in a]
        out53 += [p["text"] for p in b]
    print(f" run52 평균 {statistics.mean(map(len, out52)):.0f}자 → run53 평균 {statistics.mean(map(len, out53)):.0f}자 (500자 미만 {sum(len(t) < 500 for t in out53)}/1250)")
    gain = [len(clean_text(t).strip()) - len(clean_ext(t).strip()) for t in raw_top]
    print(f" 원문 청크 1개에서 확장 정리로 더 비는 자리: 평균 {statistics.mean(gain):.1f}자, 중앙값 {statistics.median(gain):.0f}, 20자 이상 {sum(g >= 20 for g in gain)}/1250")
    shown = 0
    for t in sorted(set(raw_top), key=lambda t: -(len(clean_text(t).strip()) - len(clean_ext(t).strip()))):
        if shown in (0, 1) or (shown >= 2 and "SHINHAN" in t) or shown >= 3:
            print(f"\n 예시 {shown + 1} (기본 정리 {len(clean_text(t).strip())}자 → 확장 정리 {len(clean_ext(t).strip())}자)\n  전: {clean_text(t).strip()[:230]!r}\n  후: {clean_ext(t).strip()[:230]!r}")
        shown += 1
        if shown == 5:
            break


if __name__ == "__main__":
    main()
