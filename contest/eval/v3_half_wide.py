"""넓힌 반씩 담기(파일 없음, 표만): run129 방식(두 모델 1위가 갈린 문항)에 더해, 두 모델의 1위가 같은 문항에도 1위 칸 = 최종 1위 후보 A의 최고점 250자 창 + 최종 2위 후보 B의 최고점 250자 창,
2위 칸 = 두 후보의 반대쪽 250자 창, 3~5위 그대로. 제외: 안전망 문항, A와 B가 겹치거나 붙은 문항. 범위: 전체 / nano 1·2위 표준화 점수 차 하위 25% / 하위 50%(문턱값은 이 셋만).
사용: python -m eval.v3_half_wide"""
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = [sys.argv[0], "stage1"]  # v3_half의 인자 처리를 건너뛰기 위한 자리 표시(아래에서 stage1은 호출하지 않는다)
import eval.build_v2 as B
from eval import v3_pathfix as PF
PF.BODY["mode"] = "np"
import importlib
import types
src = (HERE / "v3_half.py").read_text(encoding="utf-8").split("ap = argparse.ArgumentParser()")[0]
H = types.ModuleType("half")
H.__dict__["__file__"] = str(HERE / "v3_half.py")
exec(compile(src, "v3_half_part", "exec"), H.__dict__)
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.judge import coverage
from eval.v3_wide import collect

ranges = load_clause_ranges()
wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))


def has_net(r):
    if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in H.LOW:
        return True
    return bool(detect_fuzzy(r["q"])) and max(r["rows"], key=lambda p: p["score"])["ci"] not in r["src"]


def prep(split, do_score):
    R = collect(split)
    for r in R:
        a, b = r["src"][0], r["src"][1]
        ok = a is not None and b is not None and abs(a - b) > 1 and not has_net(r)
        r["differ"] = r["n1"] != r["b1"]
        r["t129"] = ok and r["differ"] and {a, b} == {r["n1"], r["b1"]}
        r["tnew"] = ok and not r["differ"]
        r["ngap"] = B.zgap([p["score"] for p in r["top"]])
    g = sorted(r["ngap"] for r in R)
    thr = {"전체": float("inf"), "하위 25%": g[int(len(R) * 0.25)], "하위 50%": g[int(len(R) * 0.5)]}
    if do_score:
        S = H.score(split, [(r["key"], r["q"], c) for r in R if r["t129"] or r["tnew"] for c in r["src"][:2]])
        for r in R:
            if r["t129"] or r["tnew"]:
                a, b = r["src"][0], r["src"][1]
                ia, ib = H.best(S, r["key"], a, "avg"), H.best(S, r["key"], b, "avg")
                opp = lambda c, i: H.windows(c)[0 if i >= len(H.windows(c)) / 2 else -1][1]  # noqa: E731
                pg = r["b5"][0]["page"]
                r["lay"] = [{"text": (H.windows(a)[ia][1] + H.windows(b)[ib][1])[:500], "page": pg}, {"text": (opp(a, ia) + opp(b, ib))[:500], "page": pg}, r["b5"][2], r["b5"][3], r["b5"][4]]
                r["bestA"] = H.windows(a)[ia][1]
    return R, thr


S, thr = prep("synth", True)
C, thrc = prep("contest", False)
n = len(S)
print(f"synth: run129 대상 {sum(r['t129'] for r in S)}문항, 새로 넓히는 대상(두 모델 1위가 같은 문항) {sum(r['tnew'] for r in S)} | 대회: run129 대상 {sum(r['t129'] for r in C)}, 새 대상 {sum(r['tnew'] for r in C)}")
for v in ("v1", "v2"):
    rank = lambda r, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None)  # noqa: E731
    base = {r["key"]: rank(r, r["lay"] if r["t129"] else r["b5"]) for r in S}
    m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
    print(f"정답 {v} | 기준(run129 방식): Hit@1 {m(base)[0]:.3f} / Hit@5 {m(base)[1]:.3f} / MRR@5 {m(base)[2]:.4f}")
    for nm in ("전체", "하위 25%", "하위 50%"):
        use = lambda r, t=thr[nm]: r["tnew"] and r["ngap"] < t  # noqa: E731
        new = {r["key"]: rank(r, r["lay"]) if use(r) else base[r["key"]] for r in S}
        fix = sum(new[k] == 1 and base[k] != 1 for k in base)
        brk = sum(base[k] == 1 and new[k] != 1 for k in base)
        nc = sum(r["tnew"] and r["ngap"] < thrc[nm] for r in C)
        print(f"  ({'가' if nm == '전체' else '나' if nm == '하위 25%' else '다'}) {nm}: 적용 {sum(use(r) for r in S)}문항 | Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} ({m(new)[2] - m(base)[2]:+.4f}) | 1위 고침 {fix} / 깸 {brk}"
              f" | 오름 {sum((new[k] or 9) < (base[k] or 9) for k in base)} / 내림 {sum((new[k] or 9) > (base[k] or 9) for k in base)} / 5위 밖으로 {sum(base[k] is not None and new[k] is None for k in base)} | 대회에서 추가로 바뀌는 문항 {nc}"
              + " | 바뀐 문항: " + (", ".join(f"{k} {base[k]}→{new[k]}" for k in base if base[k] != new[k]) or "없음"))
    risk = [r for r in S if r["tnew"] and coverage(wide[r["key"]][v], r["b5"][0]["text"]) >= 0.7 - 1e-12]
    lost = [r for r in risk if coverage(wide[r["key"]][v], r["bestA"]) < 0.7 - 1e-12]
    none = [r for r in lost if not any(coverage(wide[r["key"]][v], w[1]) >= 0.7 - 1e-12 for w in H.windows(r["src"][0]))]
    print(f"  (라) 새 대상 중 1위 청크의 500자 본문이 정답을 담는 문항 {len(risk)} → 고른 250자 창이 못 담는 문항 {len(lost)} (그중 어느 창으로도 못 담는 문항 {len(none)}: 정답이 청크 본체 밖 채움 구간에 걸침)")
