"""근거 문장 추출(Claude Haiku 5.5)로 1위 칸 만들기. 기준 = run129. 모델은 claude-haiku-5-5만(CLAUDE.md), 총비용 상한 1달러. temperature 0은 지시였으나 이 모델의 API가 temperature 인자를 받지 않아(400 오류) 지정하지 못했다 — 재현은 저장한 응답을 읽는 것으로 보장한다.
입력: 질문 + run129의 5칸에 해당하는 후보들의 원문 본문(공백 유지, 위계 접두어 포함). 정답·리더보드 정보는 넣지 않는다.
모델은 후보 번호와 근거 문장을 그대로 인용한다. 코드는 그 인용을 가공 본문(정리한 원문에서 공백·ASCII 문장부호를 뺀 글자열 T)에서 찾아(2-gram 포함률 0.9 이상) 그 위치의 원문으로 1위 칸을 만든다.
  E1: 1위 = 인용 위치를 가운데 둔 500자 연속 구간, 2위 = run129의 1위, 3~5위 = run129의 2~4위에서 새 1위와 겹치는 것을 뺀 순서. 인용이 이미 run129 1위 칸 안에 있으면 그대로 둔다.
  E3: 인용이 run129 1위 칸 밖일 때만, 1위 = 인용 주변 250자 + run129 1위 칸의 재순위 최고점 250자 창, 2위 = 두 쪽의 나머지 250자씩, 3~5위 그대로.
호출 기록(모델 ID, 프롬프트, 응답 전문, 토큰 수)은 runs/quote/<split>.json에 저장하고 다시 실행하면 저장분을 읽는다.
사용: python -m eval.v3_quote ask --split synth|contest   (API 호출, 먼저 예상 비용 출력)
      python -m eval.v3_quote eval [--make e1|e3 --run run132]
"""
import argparse
import gc
import json
import re
import statistics
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B  # noqa: E402
from eval import v3_pathfix as PF  # noqa: E402
PF.BODY["mode"] = "np"
H = types.ModuleType("half")
H.__dict__["__file__"] = str(HERE / "v3_half.py")
exec(compile((HERE / "v3_half.py").read_text(encoding="utf-8").split("ap = argparse.ArgumentParser()")[0], "v3_half_part", "exec"), H.__dict__)
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_text  # noqa: E402
from eval.judge import bigrams, coverage  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.v3_overlap import T, locate  # noqa: E402
from eval.v3_r75 import t_np  # noqa: E402
from eval.v3_wide import collect, raw_parts  # noqa: E402

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # $/백만 토큰 (rag/eval/pricing.py, 프롬프트 100,000 토큰 이하)
CAP = 1.0
QDIR = CONTEST / "runs" / "quote"
SYSTEM = """너는 한국 보험약관에서 질문의 근거 문장을 찾는 심사관이다.
질문 하나와 번호가 붙은 약관 본문 후보가 주어진다. 각 후보 첫 줄의 [ ]는 그 본문이 속한 특약 > 관 > 조 위치다.
질문에 답하는 데 필요한 근거 문장을 후보 본문에서 찾아, 후보 번호와 그 문장을 한 글자도 바꾸지 말고 그대로 적어라. 한두 문장만 적는다. 근거가 없으면 '없음'이라고 적는다.
출력은 JSON 한 줄만: {"후보": 번호, "인용": "문장"}  (근거가 없으면 {"후보": 0, "인용": "없음"})"""


def has_net(r):
    if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in H.LOW:
        return True
    return bool(detect_fuzzy(r["q"])) and max(r["rows"], key=lambda p: p["score"])["ci"] not in r["src"]


def readable(ci):
    left, cur, right = raw_parts(ci)
    return _prefix(B.META[ci], "path") + clean_text(left + cur + right).strip()


def build(split):
    """run129 방식의 문항별 구성. r['slots'] = 5칸 본문(dict), r['cands'] = [(후보 청크 ci 또는 None, 프롬프트용 본문)]"""
    R = collect(split)
    ref = None
    if split == "contest":
        ref = {x["id"]: x["contexts"] for x in json.loads((CONTEST / "runs/run129/submission_run129.json").read_text(encoding="utf-8"))["results"]}
    for r in R:
        x, y = r["src"][0], r["src"][1]
        ok = x is not None and y is not None and abs(x - y) > 1 and not has_net(r)
        r["t129"] = ok and r["n1"] != r["b1"] and {x, y} == {r["n1"], r["b1"]}
    T129 = [r for r in R if r["t129"]]
    So = H.score(split, [(r["key"], r["q"], c) for r in T129 for c in r["src"][:2]])  # run129를 만들 때 저장된 창 점수
    mism = 0
    for r in R:
        b5, src = r["b5"], r["src"]
        if r["t129"]:
            x, y = src[0], src[1]
            ia, ib = H.best(So, r["key"], x, "avg"), H.best(So, r["key"], y, "avg")
            opp = lambda c, i: H.windows(c)[0 if i >= len(H.windows(c)) / 2 else -1][1]  # noqa: E731
            pg = b5[0]["page"]
            r["slots"] = [{"text": (H.windows(x)[ia][1] + H.windows(y)[ib][1])[:500], "page": pg}, {"text": (opp(x, ia) + opp(y, ib))[:500], "page": pg}, b5[2], b5[3], b5[4]]
            r["cands"] = [(c, readable(c)) for c in src if c is not None]
            r["half"] = (x, ia)
        elif split == "contest" and has_net(r):
            net = ref[r["key"]][1]
            r["slots"] = [b5[0], {"text": net, "page": b5[0]["page"]}, b5[1], b5[2], b5[3]]
            r["cands"] = [(src[0], readable(src[0])), (None, net)] + [(c, readable(c)) for c in src[1:4] if c is not None]
        else:
            r["slots"] = list(b5)
            r["cands"] = [(c, readable(c)) for c in src if c is not None]
        if ref is not None:
            mism += [s["text"] for s in r["slots"]] != ref[r["key"]]
    if ref is not None:
        print(f"[contest] 다시 만든 5칸이 run129 파일과 다른 문항 {mism}/250", flush=True)
    return R


def prompt_of(r):
    return "질문: " + r["q"] + "\n\n" + "\n\n".join(f"후보 {i + 1}\n{txt}" for i, (_, txt) in enumerate(r["cands"]))


def cmd_ask(split):
    import anthropic
    from dotenv import dotenv_values
    QDIR.mkdir(parents=True, exist_ok=True)
    f = QDIR / f"{split}.json"
    store = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    R = build(split)
    todo = [r for r in R if r["key"] not in store]
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    spent = sum((v["in"] * PRICE_IN + v["out"] * PRICE_OUT) / 1e6 for s in QDIR.glob("*.json") if s.stem not in ("prompt", "synth_result") for v in json.loads(s.read_text(encoding="utf-8")).values())
    if todo:
        sample = todo[:: max(1, len(todo) // 5)][:5]
        tk = [client.messages.count_tokens(model=MODEL, system=SYSTEM, messages=[{"role": "user", "content": prompt_of(r)}]).input_tokens for r in sample]
        est = len(todo) * (statistics.mean(tk) * PRICE_IN + 900 * PRICE_OUT) / 1e6
        print(f"[{split}] 예상: 호출 {len(todo)}건, 입력 평균 {statistics.mean(tk):.0f}토큰, 예상 비용 ${est:.3f} | 지금까지 쓴 비용 ${spent:.3f} | 상한 ${CAP}", flush=True)
        if spent + est > CAP:
            print("상한을 넘을 것 같아 호출하지 않는다.")
            return

    def one(r):
        p = prompt_of(r)
        for attempt in range(4):
            try:
                m = client.messages.create(model=MODEL, max_tokens=2500, system=SYSTEM, messages=[{"role": "user", "content": p}])
                return r["key"], {"model": MODEL, "prompt": p, "response": "".join(b.text for b in m.content if b.type == "text"), "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]
                time.sleep(2 * (attempt + 1))
        return r["key"], {"model": MODEL, "prompt": p, "response": "", "in": 0, "out": 0, "stop": "error: " + err}
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for n, (k, v) in enumerate(ex.map(one, todo), 1):
            store[k] = v
            if n % 40 == 0 or n == len(todo):
                f.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
                cost = sum((x["in"] * PRICE_IN + x["out"] * PRICE_OUT) / 1e6 for x in store.values())
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}초) 이 셋 누적 ${cost:.3f}", flush=True)
                if spent + cost > CAP:
                    print("비용 상한에 닿아 멈춘다.")
                    break
    (QDIR / "prompt.json").write_text(json.dumps({"model": MODEL, "temperature": "지정 불가(이 모델의 API가 temperature 인자를 받지 않음, 2026-12-02 확인) — 재현은 저장한 응답으로 한다", "max_tokens": 2500, "비고": "처음에는 max_tokens 400으로 불렀으나 모델의 생각(thinking)이 출력 한도를 다 써서 214건이 빈 응답으로 잘렸다 → 2500으로 올려 그 문항만 다시 호출(잘린 기록은 synth_truncated.json에 비용 계산용으로 보관). 프롬프트는 바꾸지 않았다", "system": SYSTEM, "user": "질문: <질문>\\n\\n후보 1\\n<위계 접두어 + 원문 본문>\\n\\n후보 2 ..."}, ensure_ascii=False, indent=1), encoding="utf-8")
    cost = sum((x["in"] * PRICE_IN + x["out"] * PRICE_OUT) / 1e6 for x in store.values())
    print(f"[{split}] 호출 기록 {len(store)}건, 오류 {sum(x['stop'].startswith('error') for x in store.values())}건, 이 셋 비용 ${cost:.3f}")


def parse(resp):
    m = re.search(r"\{.*\}", resp, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        n, q = int(d.get("후보", 0)), str(d.get("인용", "")).strip()
    except Exception:  # noqa: BLE001
        return None
    return (n, q) if n >= 1 and q and q != "없음" else None


def find_quote(r, n, quote):
    """인용을 가공 본문 T에서 찾는다. (시작, 끝) 또는 None."""
    if n > len(r["cands"]) or r["cands"][n - 1][0] is None:
        return None
    ci = r["cands"][n - 1][0]
    p = locate(PF.body_text(ci), ci)
    qn = t_np(quote)
    if p is None or len(qn) < 8:
        return None
    lo, hi = max(0, p - 300), min(len(T), p + 800)
    i = T.find(qn, lo, hi)
    if i != -1:
        return i, i + len(qn)
    g = bigrams(qn)
    tot = sum(g.values()) or 1
    best, at = 0.0, None
    for s in range(lo, max(lo + 1, hi - len(qn)), 3):
        w = bigrams(T[s:s + len(qn) + 10])
        c = sum(min(k, w[b]) for b, k in g.items()) / tot
        if c > best:
            best, at = c, s
    return (at, at + len(qn)) if best >= 0.9 else None


_w = {}


def wins500(ci):
    if ci not in _w:
        body = PF.body_text(ci)
        left, cur, right = raw_parts(ci)
        Rt = clean_text(left + cur + right).strip()
        pos = [i for i, ch in enumerate(Rt) if t_np(ch)]
        if "".join(Rt[i] for i in pos) != body:
            Rt, pos = body, list(range(len(body)))
        n = len(body)
        _w[ci] = [(Rt[pos[s]:pos[min(s + 250, n) - 1] + 1], body[s:s + 250], s) for s in range(0, max(1, n - 249), 50)]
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
            sc = [float(x) for x in ce.predict(pairs, batch_size=bs, show_progress_bar=False)]
            print(f"[{m}] {split}: 1위 칸 창 {len(pairs)}개 채점", flush=True)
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


def apply(split):
    """문항별 E1·E3 구성을 붙인다. 통계 반환."""
    R = build(split)
    store = json.loads((QDIR / f"{split}.json").read_text(encoding="utf-8"))
    st = dict(n=len(R), none=0, notfound=0, inside=0, outside=0)
    need = []
    for r in R:
        r["e1"] = r["e3"] = r["e3b"] = None
        r["quote"] = None
        pr = parse(store.get(r["key"], {}).get("response", ""))
        if pr is None:
            st["none"] += 1
            continue
        r["quote"] = pr[1]
        loc = find_quote(r, *pr)
        if loc is None:
            st["notfound"] += 1
            continue
        qn = T[loc[0]:loc[1]]
        if coverage(qn, r["slots"][0]["text"]) >= 0.9:
            st["inside"] += 1
            continue
        st["outside"] += 1
        r["loc"] = loc
        r["qslot"] = pr[0] - 1  # 인용이 나온 후보의 칸 번호(0부터). 반씩 담은 문항은 후보 1·2가 1·2위 칸에 함께 들어 있다
        c = (loc[0] + loc[1]) // 2
        s = max(0, min(c - 250, len(T) - 500))
        ci = r["cands"][pr[0] - 1][0]
        new1 = {"text": T[s:s + 500], "page": B.CHUNKS[ci]["page"]}
        rest = [p for p in r["slots"][1:] if coverage(p["text"][:200], new1["text"]) < 0.7 and coverage(p["text"][-200:], new1["text"]) < 0.7]
        r["e1"] = ([new1, r["slots"][0]] + rest)[:5]
        if "half" not in r and r["src"][0] is not None:
            need.append((r["key"], r["q"], r["src"][0]))
    S5 = score500(split, need) if need else {}
    for r in R:
        if r.get("loc") is None:
            continue
        loc = r["loc"]
        c = (loc[0] + loc[1]) // 2
        s = max(0, min(c - 250, len(T) - 500))
        qa = max(s, min(c - 125, s + 250))
        qwin, qrest = T[qa:qa + 250], T[s:qa] + T[qa + 250:s + 500]
        if "half" in r:  # run129 1위 칸이 이미 두 창을 이어 붙인 문항: 앞쪽 창(배치 c 1위 후보의 최고점 창)을 쓴다
            old1 = r["slots"][0]["text"]
            owin, orest = old1[:250], old1[250:]
        elif r["src"][0] is not None:
            a = r["src"][0]
            ws = wins500(a)
            tot = [0.0] * len(ws)
            for m in H.MODELS:
                v = S5[m][f"{r['key']}|{a}"]
                mu, sd = statistics.mean(v), (statistics.pstdev(v) or 1.0)
                tot = [t + (x - mu) / sd for t, x in zip(tot, v)]
            _, owin, os_ = ws[max(range(len(ws)), key=lambda i: tot[i])]
            body = PF.body_text(a)
            orest = body[:os_] + body[os_ + 250:]
        else:
            continue
        pg = r["slots"][0]["page"]
        r["e3"] = [{"text": (qwin + owin)[:500], "page": pg}, {"text": (qrest + orest)[:500], "page": pg}] + r["slots"][2:]
        # E3b: 인용이 3~5위 칸의 후보에서 나왔으면 2위 칸을 그대로 두고, 나머지 조각은 3위 칸에, 4·5위는 3~5위 중 인용 후보의 칸을 뺀 두 칸
        k = r["qslot"]
        if "half" not in r and k >= 2 and k < len(r["slots"]):
            others = [p for i, p in enumerate(r["slots"]) if i >= 2 and i != k]
            r["e3b"] = [{"text": (qwin + owin)[:500], "page": pg}, r["slots"][1], {"text": (orest + qrest)[:500], "page": pg}] + others[:2]
        else:
            r["e3b"] = r["e3"]
    return R, st


def cmd_eval(make, run):
    ranges = load_clause_ranges()
    wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))
    S, st = apply("synth")
    n = len(S)
    cost = {f.stem: sum((x["in"] * PRICE_IN + x["out"] * PRICE_OUT) / 1e6 for x in json.loads(f.read_text(encoding="utf-8")).values()) for f in QDIR.glob("*.json") if f.stem not in ("prompt", "synth_result")}
    print(f"synth {n}문항: 인용 없음·형식 오류 {st['none']}, 인용을 원문에서 못 찾음 {st['notfound']}, 인용이 run129 1위 칸 안 {st['inside']}, 밖 {st['outside']} | 비용 " + ", ".join(f"{k} ${v:.3f}" for k, v in cost.items()) + f" (합계 ${sum(cost.values()):.3f})")
    passed = {}
    OUT = {}
    for v in ("v1", "v2"):
        rank = lambda r, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None)  # noqa: E731
        base = {r["key"]: rank(r, r["slots"]) for r in S}
        m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
        hit = lambda rs: sum(r["quote"] is not None and coverage(wide[r["key"]][v], r["quote"]) >= 0.7 - 1e-12 for r in rs)  # noqa: E731
        wrong = [r for r in S if base[r["key"]] != 1]
        print(f"정답 {v} | 기준(run129 방식): Hit@1 {m(base)[0]:.3f} / Hit@5 {m(base)[1]:.3f} / MRR@5 {m(base)[2]:.4f} | 인용이 정답 문장을 0.7 이상 담는 문항: 전체 {hit(S)}/{n} ({hit(S) / n:.1%}), 1위가 오답인 문항 {hit(wrong)}/{len(wrong)}")
        for nm in ("e1", "e3", "e3b"):
            new = {r["key"]: rank(r, r[nm]) if r[nm] else base[r["key"]] for r in S}
            OUT[(v, nm)] = (sum(base[k] is not None and new[k] is None for k in base), sum(1 / x if x else 0 for x in new.values()) / n)
            fix = sum(new[k] == 1 and base[k] != 1 for k in base)
            brk = sum(base[k] == 1 and new[k] != 1 for k in base)
            passed.setdefault(nm, []).append((brk <= 1 and fix - brk >= 4, m(new)[2]))
            print(f"  {nm.upper()}: 바뀐 문항 {sum(r[nm] is not None for r in S)} | Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} ({m(new)[2] - m(base)[2]:+.4f}) | 1위 고침 {fix} / 깸 {brk}"
                  f" | 오름 {sum((new[k] or 9) < (base[k] or 9) for k in base)} / 내림 {sum((new[k] or 9) > (base[k] or 9) for k in base)} / 5위 밖으로 {sum(base[k] is not None and new[k] is None for k in base)}"
                  " | 순위가 바뀐 문항: " + (", ".join(f"{k} {base[k]}→{new[k]}" for k in base if base[k] != new[k]) or "없음"), flush=True)
    ok = {nm: all(p for p, _ in v) for nm, v in passed.items()}
    best = max((nm for nm in ok if ok[nm]), key=lambda nm: passed[nm][1][1], default=None)
    print("채택 기준(v1·v2 모두 깸 ≤ 1, 순증 4 이상): " + ", ".join(f"{nm.upper()} {'충족' if ok[nm] else '미달'}" for nm in ok) + (f" → 2단계 판: {best.upper()}" if best else " → 대회에 적용하지 않는다"))
    (QDIR / "synth_result.json").write_text(json.dumps({"stat": st, "pass": ok, "best": best, "cost": cost}, ensure_ascii=False), encoding="utf-8")
    b_ok = all(OUT[(v, "e3b")][0] == 0 and OUT[(v, "e3b")][1] >= OUT[(v, "e3")][1] - 1e-9 for v in ("v1", "v2"))
    print("E3b 판정(v1·v2 모두 5위 밖으로 0이고 MRR@5가 E3 이상): " + ("충족 → 대회 파일은 E3b" if b_ok else "미달 → 대회 파일은 E3"))
    if make == "auto":
        make = "e3b" if (b_ok and ok.get("e3b")) else "e3"
    if make and run:
        if not ok.get(make):
            print(f"{make.upper()}가 synth 기준을 넘지 못해 파일을 만들지 않는다.")
            return
        from eval.make_run01 import check_format
        C, sc = apply("contest")
        r129 = json.loads((CONTEST / "runs/run129/submission_run129.json").read_text(encoding="utf-8"))["results"]
        out = [{"id": ref["id"], "question": ref["question"], "contexts": [p["text"][:500] for p in r[make]] if r[make] else list(ref["contexts"])} for r, ref in zip(C, r129)]
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        ch = [r for r in C if r[make]]
        print(f"대회에서 바뀌는 문항 {len(ch)}: 인용이 2위 칸 후보(또는 반씩 담은 문항의 두 후보)에서 나온 문항 {sum(r['qslot'] <= 1 or 'half' in r for r in ch)}, 3~5위 칸 후보에서 나온 문항 {sum(r['qslot'] >= 2 and 'half' not in r for r in ch)}")
        print(f"대회 250문항: 인용 없음 {sc['none']}, 못 찾음 {sc['notfound']}, 1위 칸 안 {sc['inside']}, 밖 {sc['outside']} | {run} 형식 검사:", "통과" if not errs else errs[:5],
              f"({size / 1024:.0f}KB, 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])}) | run129와 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r129))}")
        (d / "config.json").write_text(json.dumps({"run": run, "기준": "run129", "판": make.upper(), "모델": MODEL, "변경": "Claude Haiku 5.5가 후보 본문에서 근거 문장을 짚고, 코드가 그 위치의 원문을 1위 칸에 넣음(강사 고지 대상)",
                                                   "명령": f"python -m eval.v3_quote ask --split contest && python -m eval.v3_quote eval --make {make} --run {run}", "호출 기록": "runs/quote/contest.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ask", "eval"])
    ap.add_argument("--split", choices=["synth", "contest"], default="synth")
    ap.add_argument("--make", choices=["e1", "e3", "e3b", "auto"])
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.cmd == "ask":
        cmd_ask(a.split)
    else:
        cmd_eval(a.make, a.run)


if __name__ == "__main__":
    main()
