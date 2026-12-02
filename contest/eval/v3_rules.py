"""GPU 없이: 가설 16(다른 자체 평가셋이 리더보드 방향을 맞히는지), 가설 3(청크별 점수 편향 보정), 가설 4·5·6(질문 유형 규칙 N·X·T).
저장된 점수와 문자열 규칙만 쓴다. 기준 = run123, 본문 = run106 방식. 단어 목록은 지시받은 그대로 한 번만.
사용: python -m eval.v3_rules h16 | h3 | nxt [--make]"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import v3_pathfix as PF
PF.BODY["mode"] = "np"
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.select5 import select5

ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
LOW = [11, 16, 25, 27, 29, 78, 81, 113, 149, 181, 194, 195, 196, 216, 217, 218, 231]


def fb(a, b, keys=None):
    keys = keys or list(a)
    return sum(b[k] == 1 and a[k] != 1 for k in keys), sum(a[k] == 1 and b[k] != 1 for k in keys)


def h16():
    sets = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "탑다운2": "eval_set_topdown2.json", "홀드아웃": "eval_set_holdout.json"}
    cache = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    base = json.loads((CONTEST / "runs/run58/base_scores_self_at_run73.json").read_text(encoding="utf-8"))
    tot = [0, 0, 0]
    print("가설 16: 변경 1) run56 → run73(배치 c)만 저장 점수로 잴 수 있다(후보 100개 nano 점수 + 상위 20개 base 점수).")
    for name, fn in sets.items():
        items = json.loads((HERE / fn).read_text(encoding="utf-8"))
        a, b, miss = {}, {}, 0
        for qi, (it, rows) in enumerate(zip(items, cache[name])):
            rows = [{"text": p["text"], "page": p["page"], "ci": p["ci"], "score": p["score"], "emb": p["emb_rank"]} for p in rows]
            q = it["question"]
            top = B.by_score(q, rows, [p["score"] for p in rows], k=B.K)
            e1 = min(rows, key=lambda p: p["emb"])
            emb = {"text": e1["text"], "page": e1["page"]}
            a[qi] = rank(it, select5(q, top, "emb1", emb_top=emb))
            bsc = [base.get(f"{name}|{qi}|{p['ci']}") for p in top]
            if any(x is None for x in bsc):
                miss += 1
                b[qi] = a[qi]
                continue
            b[qi] = rank(it, select5(q, B.arrange_c(q, top, bsc), "emb1", emb_top=emb))
        f, k = fb(a, b)
        tot[0] += f; tot[1] += k; tot[2] += len(items)
        print(f"  {name} ({len(items)}문항): 1) 고침 {f} / 깸 {k} / 순증 {f - k:+d} [리더보드 +4] {'○' if f - k > 0 else '× (순증 0은 맞힘으로 세지 않음)' if f == k else '×'}"
              f" | Hit@1 {sum(v == 1 for v in a.values())} → {sum(v == 1 for v in b.values())}" + (f" | base 점수가 없어 건너뛴 문항 {miss}" if miss else ""))
    print(f"  넷을 합친 셋 ({tot[2]}문항): 1) 고침 {tot[0]} / 깸 {tot[1]} / 순증 {tot[0] - tot[1]:+d}")
    print("  2) run73 → run75(전체 청크 재순위)와 3) run99 → run119(위계 위치 수정): 측정 불가 — 이 네 셋에는 전체 청크(772개) nano 점수와 고친 위치의 재채점 점수가 저장돼 있지 않다(새로 채점하지 않음).")
    print("  판정: 세 방향을 모두 잴 수 있는 셋이 없어 보조 검증셋을 지정할 수 없다.")


def has_net(q, rows, src):
    if src[0] is not None and int(B.CHUNKS[src[0]]["page"]) in LOW:
        return True
    return bool(detect_fuzzy(q)) and max(rows, key=lambda p: p["score"])["ci"] not in src


def setting(split):
    """run99 순위(= run123의 순위)와 문항별 재료."""
    out = []
    for key, q, it, rows, top, bsc in PF.prep(split, False):
        b_order = B.by_score(q, top, bsc)
        order = B.arrange_c(q, top, bsc)
        bod = [PF.np_body(t) for t in PF.five(q, rows, order, None)]
        out.append(dict(key=key, q=q, it=it, rows=rows, top=top, bsc=bsc, b5=[b for b, _ in bod], src=[c for _, c in bod], n1=top[0]["ci"], b1=b_order[0]["ci"],
                        gap=max(B.zgap([p["score"] for p in top]), B.zgap(bsc))))
    return out


def one_sided(R, firsts):
    """두 모델 1위가 갈리고 최종 1·2위가 그 둘이며 한쪽만 정답인 문항에서, firsts[key](1위로 둔 청크)가 정답 쪽인 수."""
    one = right = 0
    for r in R:
        a, b = r["src"][0], r["src"][1]
        if r["n1"] != r["b1"] and a is not None and b is not None and {a, b} == {r["n1"], r["b1"]}:
            o1, o2 = passage_ok(r["it"], r["b5"][0], ranges), passage_ok(r["it"], r["b5"][1], ranges)
            if o1 != o2:
                one += 1
                f = firsts.get(r["key"], a)
                right += (o1 if f == a else o2 if f == b else 0)
    return one, right


def h3():
    import numpy as np
    res = {}
    for split in ("synth", "contest"):
        R = setting(split)
        M = np.array([[p["score"] for p in r["rows"]] for r in R])
        Z = (M - M.mean(0)) / (M.std(0) + 1e-6)
        gaps = sorted(r["gap"] for r in R)
        thr = gaps[int(len(R) * 0.25)]
        var = {"가": [], "나": [], "다": []}
        for i, r in enumerate(R):
            q, rows = r["q"], r["rows"]
            zrows = [{**p, "score": float(Z[i][p["ci"]])} for p in rows]
            # (가) 보정 nano 단독
            ztop = B.by_score(q, zrows, [p["score"] for p in zrows], k=B.K)
            var["가"].append([PF.np_body(t) for t in PF.five(q, rows, ztop, None)])
            # (나) 배치 c에서 nano 점수만 보정 점수로(상위 20개는 원래 nano로 고른 것 그대로 — base 저장 점수를 쓰기 위해)
            t2 = [{**p, "score": float(Z[i][p["ci"]])} for p in r["top"]]
            bs = {p["ci"]: s for p, s in zip(r["top"], r["bsc"])}
            t2 = B.by_score(q, t2, [p["score"] for p in t2])
            var["나"].append([PF.np_body(t) for t in PF.five(q, rows, B.arrange_c(q, t2, [bs[p["ci"]] for p in t2]), None)])
            # (다) 점수 차가 작은 하위 25%에서만 보정 nano 1위(상위 20개 안)를 1위로
            cur = list(zip(r["b5"], r["src"]))
            if r["gap"] < thr and t2[0]["ci"] != r["src"][0]:
                z1 = t2[0]["ci"]
                if z1 in r["src"]:
                    j = r["src"].index(z1)
                    cur = [cur[j]] + cur[:j] + cur[j + 1:]
                else:
                    cur = [({"text": PF.body_text(z1), "page": t2[0]["page"]}, z1)] + cur[:4]
            var["다"].append(cur)
        res[split] = (R, var)
    R, var = res["synth"]
    old = {r["key"]: rank(r["it"], r["b5"]) for r in R}
    n = len(R)
    o0 = one_sided(R, {})
    print(f"가설 3 (synth {n}문항, 기준 run123 순위·run106 본문: Hit@1 {sum(v == 1 for v in old.values()) / n:.3f}) | 한쪽만 정답인 문항 {o0[0]}개에서 배치 c {o0[1]}")
    for k, nm in (("가", "(가) 보정 nano 단독"), ("나", "(나) 배치 c의 nano만 보정 점수로"), ("다", "(다) 점수 차 하위 25%에서만 보정 nano 1위")):
        new = {r["key"]: rank(r["it"], [b for b, _ in v]) for r, v in zip(R, var[k])}
        f, b = fb(old, new)
        o = one_sided(R, {r["key"]: v[0][1] for r, v in zip(R, var[k])})
        Rc, vc = res["contest"]
        d1 = sum(r["src"][0] != v[0][1] for r, v in zip(Rc, vc[k]))
        print(f"  {nm}: 고침 {f} / 깸 {b} / 순증 {f - b:+d} | Hit@1 {sum(v == 1 for v in new.values()) / n:.3f} | 한쪽만 정답 문항 적중 {o[1]}/{o[0]} | 대회에서 1위가 바뀌는 문항 {d1} | {'synth 기준 충족' if b == 0 and f >= 2 else '기각'}")


NUM_Q = ["몇", "얼마", "언제", "며칠", "기간", "한도", "%"]
NEG = ["않", "제외", "면책", "지급하지", "보장하지", "안 되"]


def rule_n(r):
    return any(w in r["q"] for w in NUM_Q) and not re.search(r"\d", r["b5"][0]["text"]) and bool(re.search(r"\d", r["b5"][1]["text"]))


def rule_x(r):
    neg = lambda t: any(w.replace(" ", "") in t for w in NEG)  # noqa: E731  본문은 공백이 없는 가공 글자열
    return any(w in r["q"] for w in NEG) and not neg(r["b5"][0]["text"]) and neg(r["b5"][1]["text"])


def jo_title(ci):
    m = re.match(r"제\s*\d+\s*조(?:의\s*\d+)?\s*(.*)", B.META[ci]["jo"] or "")
    return m.group(1).strip() if m else ""


def rule_t(r):
    words = r["q"].split()
    grams = {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 2, len(words) + 1)}
    t1, t2 = jo_title(r["src"][0]), jo_title(r["src"][1])
    return bool(t2) and any(g in t2 for g in grams) and not any(g in t1 for g in grams)


def nxt(make):
    S, C = setting("synth"), setting("contest")
    elig = lambda r: (r["n1"] != r["b1"] and None not in r["src"][:2] and {r["src"][0], r["src"][1]} == {r["n1"], r["b1"]} and not has_net(r["q"], r["rows"], r["src"]))  # noqa: E731
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    n = len(S)
    print(f"가설 4·5·6 (대상: nano 1위 ≠ base 1위이고 최종 1·2위가 그 둘인 문항 — synth {sum(elig(r) for r in S)}, 대회 {sum(elig(r) for r in C)}. 안전망 문항 제외)")
    rules = {"N(숫자)": rule_n, "X(부정·면책)": rule_x, "T(조 제목)": rule_t, "N+X+T": lambda r: rule_n(r) or rule_x(r) or rule_t(r)}
    passed = []
    for nm, fn in rules.items():
        sw = {r["key"]: elig(r) and fn(r) for r in S}
        new = {r["key"]: rank(r["it"], ([r["b5"][1], r["b5"][0]] + r["b5"][2:]) if sw[r["key"]] else r["b5"]) for r in S}
        f, b = fb(old, new)
        swc = [r["key"] for r in C if elig(r) and fn(r)]
        ok = b == 0 and f >= 2 and len(swc) <= 10
        print(f"  규칙 {nm}: synth 맞바꾼 문항 {sum(sw.values())} | 고침 {f} / 깸 {b} / 순증 {f - b:+d} | 대회에서 1위가 바뀌는 문항 {len(swc)} | {'기준 충족' if ok else '기각'}"
              + " | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음"))
        if ok:
            passed.append((nm, swc))
    if not passed:
        print("  통과한 규칙이 없어 파일을 만들지 않는다.")
    return passed


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["h16", "h3", "nxt"])
ap.add_argument("--make", action="store_true")
a = ap.parse_args()
{"h16": h16, "h3": h3, "nxt": lambda: nxt(a.make)}[a.cmd]()
