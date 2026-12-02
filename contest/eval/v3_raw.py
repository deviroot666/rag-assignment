"""원문 버전: run99(원문 그대로 500자, 리더보드 0.9571) 위에, 제출 형식 지침("청크를 500자 이하로 만들고 원문 텍스트를 그대로 넣는다")을 지키는 것만 얹는다.
 - 공백·문장부호 제거 없음, 조각 이어 붙이기 없음. 모든 passage는 정리한 약관 원문(DC)의 연속 구간이고 500자 이하.
 - Haiku 근거 추출: 저장된 응답만 읽는다(새 API 호출 없음). 인용 위치를 가운데 둔 원문 연속 500자를 1위에, 기존 1위를 2위에, 3~5위는 기존 2~4위에서 새 1위와 겹치는 것을 뺀 순서.
     A = 첫 응답만(run132와 같은 응답), B = 세 번(첫 응답 + 재호출 2회) 중 처음으로 기존 1위 밖을 짚은 응답(run133과 같은 응답들)
 - 안전망(net): 특약 이름 제한 때문에 5칸에서 빠진 '제한 없이 본 nano 1위'를 원문 그대로 2위에 넣는다(run123의 규칙 중 원문으로 할 수 있는 부분. docling 텍스트는 쓰지 않음).
사용: python -m eval.v3_raw [--run run140]   (GPU·API 없음, 저장된 점수와 응답만)
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.v3_quote as Q  # noqa: E402  (Haiku 응답 파싱·후보 구성 재사용)
from eval import v3_pathfix as PF  # noqa: E402
import eval.build_v2 as B  # noqa: E402
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext, clean_text  # noqa: E402
from eval.judge import bigrams, coverage  # noqa: E402
from eval.v3_r75 import t_np  # noqa: E402
from eval.windows import _doc  # noqa: E402

ST = _doc()
DC = clean_text(clean_ext(ST["doc"]))           # 정리한 약관 원문(띄어쓰기·문장부호 유지)
KEEP = [i for i, ch in enumerate(DC) if t_np(ch)]
K = "".join(DC[i] for i in KEEP)                # 위치 찾기용(공백·문장부호 뺀 글자열)
RATIO = len(K) / len(ST["doc"])
MAXLEN = 500


def locate_raw(quote, ci):
    """인용문의 원문(DC) 위치 (시작, 끝). 못 찾으면 None. 판정 기준은 v3_quote와 같다(그대로 일치, 아니면 2-gram 포함률 0.9 이상)."""
    qn = t_np(quote)
    if len(qn) < 8:
        return None
    guess = int(ST["spans"][ci][0] * RATIO)
    best, p = None, K.find(qn)
    while p != -1:
        if best is None or abs(p - guess) < abs(best - guess):
            best = p
        p = K.find(qn, p + 1)
    if best is None:
        lo, hi = max(0, guess - 600), min(len(K), guess + 1500)
        g = bigrams(qn)
        tot = sum(g.values()) or 1
        sc, at = 0.0, None
        for s in range(lo, max(lo + 1, hi - len(qn)), 3):
            w = bigrams(K[s:s + len(qn) + 10])
            c = sum(min(n, w[b]) for b, n in g.items()) / tot
            if c > sc:
                sc, at = c, s
        if sc < 0.9:
            return None
        best = at
    end = min(best + len(qn), len(KEEP)) - 1
    return KEEP[best], KEEP[end] + 1


def raw_window(s, e):
    """원문 위치 (s, e)를 가운데 둔 원문 연속 구간, 500자 이하."""
    c = (s + e) // 2
    start = max(0, min(c - MAXLEN // 2, len(DC) - MAXLEN))
    if e - s <= MAXLEN:
        start = min(start, s)
        if start + MAXLEN < e:
            start = e - MAXLEN
    return DC[start:start + MAXLEN].strip()


def base(split):
    """run99 구성(원문 본문)과 Haiku 후보 목록."""
    Rq = {r["key"]: r for r in Q.build(split)}        # 저장된 응답의 후보 번호와 맞는 후보 목록
    PF.BODY["mode"] = "max"                          # run99 본문(원문 500자)
    out = []
    for r in PF.build(split, False):
        out.append(dict(key=r["key"], q=r["q"], it=r["it"], b5=list(r["b5"]), src=list(r["src"]), cands=Rq[r["key"]]["cands"], rows=Rq[r["key"]]["rows"]))
    return out


def rounds(split):
    names = [f"{split}.json", f"{split}_r2.json", f"{split}_r3.json"]
    return [json.loads((Q.QDIR / n).read_text(encoding="utf-8")) for n in names if (Q.QDIR / n).exists()]


def dup(p, new):
    return coverage(p["text"][:200], new["text"]) >= 0.7 or coverage(p["text"][-200:], new["text"]) >= 0.7


def apply(R, RS, use_rounds, use_net):
    st = dict(changed=0, inside=0, notfound=0, net=0)
    for r in R:
        cur = list(r["b5"])
        if use_net and detect_fuzzy(r["q"]):
            free1 = max(r["rows"], key=lambda p: p["score"])
            if free1["ci"] not in r["src"]:
                PF.BODY["mode"] = "max"
                cur = [cur[0], {"text": PF.body_text(free1["ci"]), "page": free1["page"]}] + cur[1:4]
                st["net"] += 1
        pick = None
        for store in RS[:use_rounds]:
            pr = Q.parse(store.get(r["key"], {}).get("response", ""))
            if not pr or pr[0] > len(r["cands"]) or r["cands"][pr[0] - 1][0] is None:
                continue
            ci = r["cands"][pr[0] - 1][0]
            loc = locate_raw(pr[1], ci)
            if loc is None:
                st["notfound"] += 1
                continue
            if coverage(pr[1], cur[0]["text"]) >= 0.9:
                st["inside"] += 1
                continue
            pick = (loc, ci)
            break
        if pick:
            (s, e), ci = pick
            new1 = {"text": raw_window(s, e), "page": B.CHUNKS[ci]["page"]}
            rest = [p for p in cur[1:] if not dup(p, new1)]
            cur = ([new1] + ([cur[0]] if not dup(cur[0], new1) else []) + rest)[:5]
            st["changed"] += 1
            # 겹쳐서 빠진 칸은 재순위 점수 순 다음 후보(원문 500자)로 채운다
            PF.BODY["mode"] = "max"
            for p in sorted(r["rows"], key=lambda x: -x["score"]):
                if len(cur) >= 5:
                    break
                cand = {"text": PF.body_text(p["ci"]), "page": p["page"]}
                if not any(cand["text"] == c["text"] or dup(cand, c) or dup(c, cand) for c in cur):
                    cur.append(cand)
        r["out"] = cur
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))
    S, RS = base("synth"), rounds("synth")
    n = len(S)
    variants = {"run99 (원문 기준)": (0, False), "A: run99 + Haiku 첫 응답": (1, False), "B: run99 + Haiku 세 번": (3, False), "C: B + 안전망(원문)": (3, True)}
    results = {}
    for name, (k, net) in variants.items():
        st = apply(S, RS, k, net)
        res = {}
        for v in ("v1", "v2"):
            rk = {r["key"]: next((i + 1 for i, p in enumerate(r["out"]) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None) for r in S}
            res[v] = rk
        results[name] = (res, st)
    base_res = results["run99 (원문 기준)"][0]
    m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
    print(f"synth {n}문항 (기준 = run99 원문 구성)")
    for name, (res, st) in results.items():
        line = f"  {name}: 바뀐 문항 {st['changed']}, 안전망 {st['net']}"
        for v in ("v1", "v2"):
            o, nw = base_res[v], res[v]
            fix = sum(nw[k] == 1 and o[k] != 1 for k in o)
            brk = sum(o[k] == 1 and nw[k] != 1 for k in o)
            outn = sum(o[k] is not None and nw[k] is None for k in o)
            line += f" | {v}: Hit@1 {m(nw)[0]:.3f} / Hit@5 {m(nw)[1]:.3f} / MRR@5 {m(nw)[2]:.4f}, 고침 {fix} / 깸 {brk} / 5위 밖으로 {outn}"
        print(line, flush=True)
    # 대회 파일: synth v2 MRR@5가 가장 높은 판(동점이면 바꾸는 문항이 적은 판)
    order = sorted([k for k in variants if k != "run99 (원문 기준)"], key=lambda k: (-m(results[k][0]["v2"])[2], results[k][1]["changed"]))
    best = order[0]
    print(f"대회 파일로 만들 판: {best}")
    C, RC = base("contest"), rounds("contest")
    k, net = variants[best]
    st = apply(C, RC, k, net)
    r99 = json.loads((CONTEST / "runs/run99/submission_run99.json").read_text(encoding="utf-8"))["results"]
    same_base = sum([p["text"][:500] for p in r["b5"]] == ref["contexts"] for r, ref in zip(C, r99))
    out = [{"id": r["key"], "question": r["q"], "contexts": [p["text"][:500] for p in r["out"]]} for r in C]
    ps = [p for x in out for p in x["contexts"]]
    lens = [len(p) for p in ps]
    print(f"대회 250문항: 바뀐 문항 {st['changed']}, 안전망 {st['net']}, 인용이 기존 1위 안 {st['inside']}, 위치 못 찾음 {st['notfound']} | run99 재현 일치 {same_base}/250 | run99와 1위가 다른 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r99))}")
    print(f"원문 검사: 최대 길이 {max(lens)}자, 평균 {statistics.mean(lens):.0f}자, 띄어쓰기가 없는 passage {sum(' ' not in p for p in ps)}개, 바뀐 passage 중 원문 연속 구간이 아닌 것 {sum(p not in DC for x, y in zip(out, r99) for p, q in zip(x['contexts'], y['contexts']) if p != q)}개")
    if a.run:
        from eval.make_run01 import check_format
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, 칸 수 {set(len(x['contexts']) for x in out)})")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run99 (원문 그대로)", "판": best,
                                                   "변경": "원문 그대로 지킴: 공백·문장부호 제거 없음, 이어 붙이기 없음. Haiku 저장 응답(새 호출 없음)이 짚은 위치를 가운데 둔 원문 연속 500자를 1위로",
                                                   "명령": "python -m eval.v3_raw --run " + a.run, "API": "새 호출 없음(runs/quote/ 저장 응답 사용)"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
