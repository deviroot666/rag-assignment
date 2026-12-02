"""넓힌 반씩 담기 수정판(한 번만 판정). 기준 = run129.
 수정 1: 250자 창을 청크 본체가 아니라 기존 500자 passage(채움 포함) 전체에서 50자 간격으로 고른다. 1위 칸 = A 최고점 창 + B 최고점 창, 2위 칸 = A 나머지 250자 + B 나머지 250자(앞 조각 + 뒤 조각). 3~5위 그대로.
 수정 2: 새 대상(두 모델의 1위가 같은 문항) 중 nano의 2위 = base의 2위인 문항만.
 범위: (1) 수정 1 + 전체 / (2) 수정 1 + 수정 2 / (3) 기존 창 + 수정 2 / (4) 기존 28문항에 수정 1만.
창 점수 runs/v2/half500_<모델>_<split>.json. 사용: python -m eval.v3_half2 [--run run130]"""
import argparse
import gc
import json
import statistics
import sys
import time
import types
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import v3_pathfix as PF
PF.BODY["mode"] = "np"
H = types.ModuleType("half")
H.__dict__["__file__"] = str(HERE / "v3_half.py")
exec(compile((HERE / "v3_half.py").read_text(encoding="utf-8").split("ap = argparse.ArgumentParser()")[0], "v3_half_part", "exec"), H.__dict__)
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.fill import clean_text
from eval.judge import coverage
from eval.path_index import _prefix
from eval.v3_r75 import t_np
from eval.v3_wide import collect, raw_parts

ap = argparse.ArgumentParser()
ap.add_argument("--run")
a = ap.parse_args()
ranges = load_clause_ranges()
wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))
W, STEP = 250, 50
_w, MIS = {}, set()


def wins500(ci):
    """기존 500자 passage 안의 250자 창들: [(읽을 수 있는 원문, 가공 글자열, 시작 위치)]"""
    if ci not in _w:
        body = PF.body_text(ci)
        left, cur, right = raw_parts(ci)
        R = clean_text(left + cur + right).strip()
        pos = [i for i, ch in enumerate(R) if t_np(ch)]
        if "".join(R[i] for i in pos) != body:  # 원문 대응이 어긋나면 가공 글자열을 그대로 채점 입력으로 쓴다
            MIS.add(ci)
            R, pos = body, list(range(len(body)))
        n = len(body)
        starts = list(range(0, max(1, n - W + 1), STEP))
        _w[ci] = [(R[pos[s]:pos[min(s + W, n) - 1] + 1], body[s:s + W], s) for s in starts]
    return _w[ci]


def score500(split, jobs):
    res = {}
    for m, (name, half, bs) in H.MODELS.items():
        f = B.V2 / f"half500_{m}_{split}.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs) if f"{k}|{ci}" not in s]
        if todo:
            import torch
            from sentence_transformers import CrossEncoder
            torch.manual_seed(42)
            ce = CrossEncoder(name, device="cuda", max_length=512, **({"model_kwargs": {"torch_dtype": torch.float16}} if half else {}))
            pairs, idx = [], []
            for k, q, ci in todo:
                ws = wins500(ci)
                idx.append((f"{k}|{ci}", len(ws)))
                pairs += [(q, _prefix(B.META[ci], "path") + raw) for raw, _, _ in ws]
            t0 = time.time()
            sc = []
            for b in range(0, len(pairs), 600):
                sc += [float(x) for x in ce.predict(pairs[b:b + 600], batch_size=bs, show_progress_bar=False)]
            print(f"[{m}] {split}: 500자 본문의 창 {len(pairs)}개 채점 ({time.time() - t0:.0f}초)", flush=True)
            p = 0
            for key, n in idx:
                s[key] = sc[p:p + n]
                p += n
            f.write_text(json.dumps(s), encoding="utf-8")
            del ce
            gc.collect()
            torch.cuda.empty_cache()
        res[m] = s
    return res


def best500(S, key, ci):
    ws = wins500(ci)
    if len(ws) == 1:
        return 0
    tot = [0.0] * len(ws)
    for m in H.MODELS:
        v = S[m][f"{key}|{ci}"]
        mu, sd = statistics.mean(v), (statistics.pstdev(v) or 1.0)
        tot = [t + (x - mu) / sd for t, x in zip(tot, v)]
    return max(range(len(ws)), key=lambda i: tot[i])


def has_net(r):
    if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in H.LOW:
        return True
    return bool(detect_fuzzy(r["q"])) and max(r["rows"], key=lambda p: p["score"])["ci"] not in r["src"]


def prep(split):
    R = collect(split)
    for r in R:
        x, y = r["src"][0], r["src"][1]
        ok = x is not None and y is not None and abs(x - y) > 1 and not has_net(r)
        differ = r["n1"] != r["b1"]
        r["t129"] = ok and differ and {x, y} == {r["n1"], r["b1"]}
        r["tnew"] = ok and not differ
        r["m2"] = r["tnew"] and len(r["top"]) > 1 and r["top"][1]["ci"] == r["b_order"][1]["ci"]
    T = [r for r in R if r["t129"] or r["tnew"]]
    S5 = score500(split, [(r["key"], r["q"], c) for r in T for c in r["src"][:2]])
    So = H.score(split, [(r["key"], r["q"], c) for r in T for c in r["src"][:2]])
    bad = 0
    for r in T:
        x, y = r["src"][0], r["src"][1]
        pg = r["b5"][0]["page"]
        # 기존 창(청크 본체, run129 방식)
        ia, ib = H.best(So, r["key"], x, "avg"), H.best(So, r["key"], y, "avg")
        opp = lambda c, i: H.windows(c)[0 if i >= len(H.windows(c)) / 2 else -1][1]  # noqa: E731
        r["old"] = [{"text": (H.windows(x)[ia][1] + H.windows(y)[ib][1])[:500], "page": pg}, {"text": (opp(x, ia) + opp(y, ib))[:500], "page": pg}, r["b5"][2], r["b5"][3], r["b5"][4]]
        # 수정 1(500자 본문 전체에서 창, 2위 칸 = 나머지)
        parts = []
        for c in (x, y):
            body = PF.body_text(c)
            _, wtxt, s = wins500(c)[best500(S5, r["key"], c)]
            parts.append((wtxt, body[:s] + body[s + W:], body))
        first, second = parts[0][0] + parts[1][0], parts[0][1] + parts[1][1]
        bad += not (len(first) <= 500 and len(second) <= 500 and all(sorted(p[0] + p[1]) == sorted(p[2]) for p in parts))
        r["new"] = [{"text": first[:500], "page": pg}, {"text": second[:500], "page": pg}, r["b5"][2], r["b5"][3], r["b5"][4]]
        r["bestA"] = parts[0][0]
    print(f"[{split}] run129 대상 {sum(r['t129'] for r in R)}, 새 대상 {sum(r['tnew'] for r in R)}, 그중 nano 2위 = base 2위 {sum(r['m2'] for r in R)} | 1·2위 칸이 기존 두 passage의 글자를 모두 담는지 검사 실패 {bad}/{len(T)} | 원문 대응이 어긋난 청크 {len(MIS)}", flush=True)
    return R


S = prep("synth")
C = prep("contest")
n = len(S)
RANGES = {"(1) 수정 1 + 전체": lambda r: "new" if (r["t129"] or r["tnew"]) else None, "(2) 수정 1 + 수정 2": lambda r: "new" if (r["t129"] or r["m2"]) else None,
          "(3) 기존 창 + 수정 2": lambda r: "old" if (r["t129"] or r["m2"]) else None, "(4) 기존 28문항에 수정 1만": lambda r: "new" if r["t129"] else None}
print("앞서 고친·깨진 문항이 수정 2 대상에 드는가: " + ", ".join(f"{r['key']} {'○' if r['m2'] else '×'}" for r in S if r["key"] in ("sy090", "sy140", "sy150", "sy192", "sy211", "sy103", "sy243")))
passed = []
res = {}
for v in ("v1", "v2"):
    rank = lambda r, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None)  # noqa: E731
    base = {r["key"]: rank(r, r["old"] if r["t129"] else r["b5"]) for r in S}
    m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
    print(f"정답 {v} | 기준(run129 방식): Hit@1 {m(base)[0]:.3f} / Hit@5 {m(base)[1]:.3f} / MRR@5 {m(base)[2]:.4f}")
    for nm, fn in RANGES.items():
        new = {r["key"]: rank(r, r[fn(r)]) if fn(r) else base[r["key"]] for r in S}
        fix = sum(new[k] == 1 and base[k] != 1 for k in base)
        brk = sum(base[k] == 1 and new[k] != 1 for k in base)
        outn = sum(base[k] is not None and new[k] is None for k in base)
        r129 = lambda r: r["old"] if r["t129"] else r["b5"]  # noqa: E731
        nc = sum(fn(r) is not None and [p["text"] for p in r[fn(r)]] != [p["text"] for p in r129(r)] for r in C)
        res[(v, nm)] = (fix, brk, outn, nc)
        print(f"  {nm}: Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} ({m(new)[2] - m(base)[2]:+.4f}) | 1위 고침 {fix} / 깸 {brk} | 오름 {sum((new[k] or 9) < (base[k] or 9) for k in base)} / 내림 {sum((new[k] or 9) > (base[k] or 9) for k in base)} / 5위 밖으로 {outn}"
              f" | 대회에서 run129와 달라지는 문항 {nc} | 바뀐 문항: " + (", ".join(f"{k} {base[k]}→{new[k]}" for k in base if base[k] != new[k]) or "없음"), flush=True)
    risk = [r for r in S if r["tnew"] and coverage(wide[r["key"]][v], r["b5"][0]["text"]) >= 0.7 - 1e-12]
    lost = [r for r in risk if coverage(wide[r["key"]][v], r["bestA"]) < 0.7 - 1e-12]
    lost2 = [r for r in lost if coverage(wide[r["key"]][v], r["new"][0]["text"]) < 0.7 - 1e-12]
    print(f"  (라) 새 대상 중 1위 passage가 정답을 담는 문항 {len(risk)} → 수정 1로 고른 A의 250자 창이 못 담는 문항 {len(lost)}, 1위 칸 전체(A 창 + B 창)로도 못 담는 문항 {len(lost2)}")
for nm in RANGES:
    if nm.startswith("(4)"):
        continue
    f2, b2, o2, nc = res[("v2", nm)]
    if b2 == 0 and o2 == 0 and f2 >= 3 and res[("v1", nm)][1] == 0:
        passed.append((nc, nm))
print("채택 기준(v2 깸 0·5위 밖으로 0·고침 3 이상, v1 깸 0)을 넘는 범위: " + (", ".join(nm for _, nm in sorted(passed)) or "없음 → 넓힌 반씩 담기는 접는다"))
if a.run and passed:
    from eval.make_run01 import check_format
    nm = sorted(passed)[0][1]
    fn = RANGES[nm]
    r129 = json.loads((CONTEST / "runs/run129/submission_run129.json").read_text(encoding="utf-8"))["results"]
    out = [{"id": ref["id"], "question": ref["question"], "contexts": [p["text"][:500] for p in r[fn(r)]] if fn(r) else list(ref["contexts"])} for r, ref in zip(C, r129)]
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{a.run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{a.run} ({nm}) 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run129와 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r129))}, 3~5위가 다른 문항 {sum(x['contexts'][2:] != y['contexts'][2:] for x, y in zip(out, r129))}")
    (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run129", "범위": nm, "명령": "python -m eval.v3_half2 --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
