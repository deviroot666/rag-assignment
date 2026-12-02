"""run133: run132에 Haiku 5.5 재호출 2회의 근거 추출을 더한다. 기준 = run132. 모델 claude-haiku-5-5, 프롬프트·출력 한도(2,500)는 run132 때와 같다(eval.v3_quote의 SYSTEM·prompt_of 그대로).
새 응답은 회차별로 runs/quote/<split>_r2.json, _r3.json에 저장하고 다시 실행하면 저장분을 읽는다. 이 작업의 비용 상한 1달러(r2·r3 파일만 합산).
대상: 재호출 두 번 중 한 번이라도 인용 위치가 run132의 1위 칸 밖인 문항(둘 다 밖이면 1위 칸과 덜 겹치는 쪽).
 경우 1) run132의 1위 칸이 연속 500자 한 구간: 1위 = 새 인용 주변 250자 + 기존 1위의 재순위 최고점 250자 창. 인용이 2위 칸 후보에서 나왔으면 2위 = 두 쪽의 나머지, 3~5위 그대로.
          3~5위 칸 후보에서 나왔으면 2위 그대로, 3위 = 두 쪽의 나머지, 4·5위 = 3~5위 중 인용 후보의 칸을 뺀 두 칸. (run132의 E3b와 같은 배치)
 경우 2) run132의 1위 칸이 이미 250자 두 구간: 1위 = 두 구간을 각각 재순위 최고점 166자 창으로 줄인 것 + 새 인용 주변 168자, 2위 = run132의 1위 칸, 3~5위 = run132의 2~4위.
사용: python -m eval.v3_quote2 ask --split synth|contest --round 2|3
      python -m eval.v3_quote2 eval [--run run133]
"""
import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.v3_quote as Q  # noqa: E402
from eval.v3_quote import B, H, PF, QDIR, T, coverage  # noqa: E402

CAP = 1.0


def cost_new():
    return sum((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for f in QDIR.glob("*_r[2-5].json") for v in json.loads(f.read_text(encoding="utf-8")).values())


def cmd_ask(split, rnd):
    import anthropic
    from dotenv import dotenv_values
    f = QDIR / f"{split}_r{rnd}.json"
    store = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    R = Q.build(split)
    first = json.loads((QDIR / f"{split}.json").read_text(encoding="utf-8"))
    assert all(Q.prompt_of(r) == first[r["key"]]["prompt"] for r in R), "프롬프트가 run132 때와 다르다"
    todo = [r for r in R if r["key"] not in store or store[r["key"]]["stop"] != "end_turn"]
    grp = "*_r[23].json" if rnd <= 3 else "*_r[45].json"  # 비용 상한은 작업별: run133용 2·3회차 $1, run134용 4·5회차 $0.5
    cap = CAP if rnd <= 3 else 0.5
    spent = sum((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for g in QDIR.glob(grp) for v in json.loads(g.read_text(encoding="utf-8")).values())
    avg = statistics.mean((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for v in first.values())
    print(f"[{split} r{rnd}] 예상: 호출 {len(todo)}건 × 평균 ${avg:.5f} = ${len(todo) * avg:.3f} | 이 작업에서 지금까지 ${spent:.3f} | 상한 ${cap}", flush=True)
    if spent + len(todo) * avg > cap:
        print("상한을 넘을 것 같아 호출하지 않는다.")
        return
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])

    def one(r):
        p = Q.prompt_of(r)
        err = ""
        for attempt in range(4):
            try:
                m = client.messages.create(model=Q.MODEL, max_tokens=2500, system=Q.SYSTEM, messages=[{"role": "user", "content": p}])
                return r["key"], {"model": Q.MODEL, "prompt": p, "response": "".join(b.text for b in m.content if b.type == "text"), "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]
                time.sleep(2 * (attempt + 1))
        return r["key"], {"model": Q.MODEL, "prompt": p, "response": "", "in": 0, "out": 0, "stop": "error: " + err}
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for n, (k, v) in enumerate(ex.map(one, todo), 1):
            store[k] = v
            if n % 50 == 0 or n == len(todo):
                f.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
    print(f"[{split} r{rnd}] 기록 {len(store)}건, 정상 종료가 아닌 응답 {sum(v['stop'] != 'end_turn' for v in store.values())}건 | 이 작업 누적 ${cost_new():.3f}")


_sc = {}


def score_texts(q, texts):
    """(질문, 가공 글자열 조각) 점수: nano·base 표준화 평균(조각들 사이). 166자 창 고르기용. 저장: runs/v2/piece_scores.json"""
    f = B.V2 / "piece_scores.json"
    if not _sc and f.exists():
        _sc.update(json.loads(f.read_text(encoding="utf-8")))
    key = lambda m, t: m + "|" + hashlib.md5((q + "\x00" + t).encode("utf-8")).hexdigest()  # noqa: E731
    return [sum(_sc[key(m, t)] for m in H.MODELS) for t in texts] if all(key(m, t) in _sc for m in H.MODELS for t in texts) else None


def fill_scores(jobs):
    f = B.V2 / "piece_scores.json"
    if not _sc and f.exists():
        _sc.update(json.loads(f.read_text(encoding="utf-8")))
    key = lambda m, q, t: m + "|" + hashlib.md5((q + "\x00" + t).encode("utf-8")).hexdigest()  # noqa: E731
    for m, (name, half, bs) in H.MODELS.items():
        todo = [(q, t) for q, t in dict.fromkeys(jobs) if key(m, q, t) not in _sc]
        if not todo:
            continue
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        ce = CrossEncoder(name, device="cuda", max_length=512, **({"model_kwargs": {"torch_dtype": torch.float16}} if half else {}))
        sc = ce.predict(todo, batch_size=bs, show_progress_bar=False)
        # 모델별 점수 크기가 달라 문항 안에서 표준화해 저장한다
        byq = {}
        for (q, t), x in zip(todo, sc):
            byq.setdefault(q, []).append((t, float(x)))
        for q, lst in byq.items():
            v = [x for _, x in lst]
            mu, sd = statistics.mean(v), (statistics.pstdev(v) or 1.0)
            for t, x in lst:
                _sc[key(m, q, t)] = (x - mu) / sd
        print(f"[{m}] 조각 {len(todo)}개 채점", flush=True)
        del ce
        gc.collect()
        torch.cuda.empty_cache()
    f.write_text(json.dumps(_sc), encoding="utf-8")


def sub166(piece):
    n = len(piece)
    return [piece[s:s + 166] for s in sorted({0, max(0, (n - 166) // 2), max(0, n - 166)})]


def state(split):
    """run132 방식의 문항별 현재 구성과 재호출 인용."""
    R, st = Q.apply(split)
    rounds = [json.loads((QDIR / f"{split}_r{k}.json").read_text(encoding="utf-8")) for k in (2, 3)]
    first = json.loads((QDIR / f"{split}.json").read_text(encoding="utf-8"))
    same = diff = 0
    for r in R:
        r["cur"] = r["e3b"] or r["slots"]
        r["contig"] = r["e3b"] is None and "half" not in r
        locs = []
        for store in [first] + rounds:
            pr = Q.parse(store.get(r["key"], {}).get("response", ""))
            loc = Q.find_quote(r, *pr) if pr else None
            locs.append((pr, loc))
        sp = [loc for _, loc in locs]
        if all(x is not None for x in sp) and all(max(0, min(sp[0][1], x[1]) - max(sp[0][0], x[0])) >= 0.5 * min(sp[0][1] - sp[0][0], x[1] - x[0]) for x in sp[1:]):
            same += 1
        else:
            diff += 1
        best = None
        for pr, loc in locs[1:]:
            if loc is None:
                continue
            cv = coverage(T[loc[0]:loc[1]], r["cur"][0]["text"])
            if cv < 0.9 and (best is None or cv < best[0]):
                best = (cv, pr, loc)
        r["nq"] = best
    return R, same, diff


def plan(R, split):
    """대상 문항의 새 구성 r['new'](경우 1 또는 2)를 만든다."""
    jobs, need500 = [], []
    for r in R:
        if not r["nq"]:
            continue
        if r["contig"] and r["src"][0] is not None:
            need500.append((r["key"], r["q"], r["src"][0]))
        elif not r["contig"]:
            first = r["cur"][0]["text"]
            for piece in (first[:250], first[250:]):
                jobs += [(r["q"], w) for w in sub166(piece)]
    S5 = Q.score500(split, need500) if need500 else {}
    if jobs:
        fill_scores(jobs)
    n1 = n2 = 0
    for r in R:
        r["new"] = None
        r["case"] = 0
        if not r["nq"]:
            continue
        _, pr, loc = r["nq"]
        c = (loc[0] + loc[1]) // 2
        cur = r["cur"]
        pg = cur[0]["page"]
        if r["contig"] and r["src"][0] is not None:
            s = max(0, min(c - 250, len(T) - 500))
            qa = max(s, min(c - 125, s + 250))
            qwin, qrest = T[qa:qa + 250], T[s:qa] + T[qa + 250:s + 500]
            a = r["src"][0]
            ws = Q.wins500(a)
            tot = [0.0] * len(ws)
            for m in H.MODELS:
                v = S5[m][f"{r['key']}|{a}"]
                mu, sd = statistics.mean(v), (statistics.pstdev(v) or 1.0)
                tot = [t + (x - mu) / sd for t, x in zip(tot, v)]
            _, owin, os_ = ws[max(range(len(ws)), key=lambda i: tot[i])]
            body = PF.body_text(a)
            orest = body[:os_] + body[os_ + 250:]
            k = pr[0] - 1
            if k >= 2 and k < len(cur):
                others = [p for i, p in enumerate(cur) if i >= 2 and i != k]
                r["new"] = [{"text": (qwin + owin)[:500], "page": pg}, cur[1], {"text": (orest + qrest)[:500], "page": pg}] + others[:2]
            else:
                r["new"] = [{"text": (qwin + owin)[:500], "page": pg}, {"text": (qrest + orest)[:500], "page": pg}] + cur[2:]
            r["case"] = 1
            n1 += 1
        elif not r["contig"]:
            first = cur[0]["text"]
            parts = []
            for piece in (first[:250], first[250:]):
                ws = sub166(piece)
                sc = score_texts(r["q"], ws)
                parts.append(ws[max(range(len(ws)), key=lambda i: sc[i])] if sc else ws[0])
            qs = max(0, min(c - 84, len(T) - 168))
            r["new"] = [{"text": (parts[0] + parts[1] + T[qs:qs + 168])[:500], "page": pg}, cur[0], cur[1], cur[2], cur[3]]
            r["case"] = 2
            n2 += 1
    return n1, n2


def cmd_eval(run):
    from eval.evaluate import load_clause_ranges, passage_ok
    ranges = load_clause_ranges()
    wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))
    S, same, diff = state("synth")
    n1, n2 = plan(S, "synth")
    n = len(S)
    print(f"synth {n}문항: 세 번(기존 1회 + 새 2회)의 인용 위치가 모두 같은 문항 {same}, 하나라도 다른 문항 {diff} | 대상 {n1 + n2}문항 (경우 1: {n1}, 경우 2: {n2}) | 이 작업 비용 ${cost_new():.3f}")
    verdict = {}
    for v in ("v1", "v2"):
        rank = lambda r, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None)  # noqa: E731
        base = {r["key"]: rank(r, r["cur"]) for r in S}
        m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
        print(f"정답 {v} | 기준(run132 방식): Hit@1 {m(base)[0]:.3f} / Hit@5 {m(base)[1]:.3f} / MRR@5 {m(base)[2]:.4f}")
        for nm, use in (("경우 1 + 2", lambda r: r["new"] is not None), ("경우 1만", lambda r: r["new"] is not None and r["case"] == 1)):
            new = {r["key"]: rank(r, r["new"]) if use(r) else base[r["key"]] for r in S}
            fix = sum(new[k] == 1 and base[k] != 1 for k in base)
            brk = sum(base[k] == 1 and new[k] != 1 for k in base)
            outn = sum(base[k] is not None and new[k] is None for k in base)
            verdict.setdefault(nm, []).append(brk == 0 and outn == 0)
            print(f"  {nm}: 바뀐 문항 {sum(use(r) for r in S)} | Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} ({m(new)[2] - m(base)[2]:+.4f}) | 1위 고침 {fix} / 깸 {brk}"
                  f" | 오름 {sum((new[k] or 9) < (base[k] or 9) for k in base)} / 내림 {sum((new[k] or 9) > (base[k] or 9) for k in base)} / 5위 밖으로 {outn}"
                  " | 순위가 바뀐 문항: " + (", ".join(f"{k} {base[k]}→{new[k]}" for k in base if base[k] != new[k]) or "없음"), flush=True)
    pick = "경우 1 + 2" if all(verdict["경우 1 + 2"]) else "경우 1만" if all(verdict["경우 1만"]) else None
    print("판정(v1·v2 모두 깸 0, 5위 밖으로 0): " + (f"{pick} 판으로 대회 파일" if pick else "두 판 모두 깸이 있어 파일을 만들지 않는다"))
    if not (run and pick):
        return
    C, same, diff = state("contest")
    n1, n2 = plan(C, "contest")
    use = (lambda r: r["new"] is not None) if pick == "경우 1 + 2" else (lambda r: r["new"] is not None and r["case"] == 1)
    tg = [r for r in C if use(r)]
    print(f"대회 250문항: 세 번의 인용 위치가 모두 같은 문항 {same}, 하나라도 다른 문항 {diff} | 대상 {len(tg)}문항 (경우 1: {sum(r['case'] == 1 for r in tg)}, 경우 2: {sum(r['case'] == 2 for r in tg)}) | 누적 비용(이 작업) ${cost_new():.3f}")
    if not tg:
        print("대상 문항이 0개라 파일을 만들지 않는다.")
        return
    from eval.make_run01 import check_format
    r132 = json.loads((CONTEST / "runs/run132/submission_run132.json").read_text(encoding="utf-8"))["results"]
    mism = sum([p["text"][:500] for p in r["cur"]] != ref["contexts"] for r, ref in zip(C, r132))
    out = [{"id": ref["id"], "question": ref["question"], "contexts": [p["text"][:500] for p in r["new"]] if use(r) else list(ref["contexts"])} for r, ref in zip(C, r132)]
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(out)}문항, 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])})"
          f" | run132와 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r132))} | 코드로 다시 만든 run132 구성이 파일과 다른 문항 {mism}")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run132", "판": pick, "모델": Q.MODEL, "변경": "run132에 Haiku 5.5 재호출 2회의 근거 추출을 더함(강사 고지 대상)",
                                               "명령": "python -m eval.v3_quote2 ask --split contest --round 2 / --round 3 → python -m eval.v3_quote2 eval --run " + run, "호출 기록": "runs/quote/contest_r2.json, contest_r3.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def cmd_eval134(run):
    """run134: run133 기준. Haiku 추가 재호출(4·5회차)의 인용이 run133의 1위 칸 밖인 문항에 같은 경우 1 / 경우 2 규칙을 적용한다. (다른 모델 호출 없음 — 사용자 결정)"""
    from eval.make_run01 import check_format
    C, _, _ = state("contest")
    plan(C, "contest")
    r133 = json.loads((CONTEST / "runs/run133/submission_run133.json").read_text(encoding="utf-8"))["results"]
    for r in C:
        if r["new"] is not None:
            r["cur"], r["contig"] = r["new"], False
    mism = sum([p["text"][:500] for p in r["cur"]] != ref["contexts"] for r, ref in zip(C, r133))
    rounds = [json.loads((QDIR / f"contest_r{k}.json").read_text(encoding="utf-8")) for k in (4, 5)]
    prev = [json.loads((QDIR / f).read_text(encoding="utf-8")) for f in ("contest.json", "contest_r2.json", "contest_r3.json")]
    inside = [0, 0]
    newpos = 0
    for r in C:
        best = None
        old_locs = []
        for st in prev:
            pr = Q.parse(st.get(r["key"], {}).get("response", ""))
            old_locs.append(Q.find_quote(r, *pr) if pr else None)
        for i, st in enumerate(rounds):
            pr = Q.parse(st.get(r["key"], {}).get("response", ""))
            loc = Q.find_quote(r, *pr) if pr else None
            if loc is None:
                continue
            cv = coverage(T[loc[0]:loc[1]], r["cur"][0]["text"])
            inside[i] += cv >= 0.9
            if cv < 0.9 and (best is None or cv < best[0]):
                best = (cv, pr, loc)
        r["nq"] = best
        if best:
            loc = best[2]
            newpos += not any(o is not None and max(0, min(o[1], loc[1]) - max(o[0], loc[0])) >= 0.5 * min(o[1] - o[0], loc[1] - loc[0]) for o in old_locs)
    n1, n2 = plan(C, "contest")
    tg = [r for r in C if r["new"] is not None]
    c45 = sum((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for k in (4, 5) for v in json.loads((QDIR / f"contest_r{k}.json").read_text(encoding="utf-8")).values())
    print(f"코드로 다시 만든 run133 구성이 파일과 다른 문항 {mism}/250")
    print(f"Haiku 4·5회차: 인용이 run133 1위 칸 안인 문항 {inside[0]} / {inside[1]} | 대상(둘 중 하나라도 밖) {len(tg)}문항 — 경우 1: {n1}, 경우 2: {n2} | 그중 앞선 세 번의 인용과 겹치지 않는 새 위치 {newpos} | 4·5회차 비용 ${c45:.3f}")
    for r in tg:
        print(f"  {r['key']}: 경우 {r['case']}, 인용이 1위 칸과 겹치는 비율 {r['nq'][0]:.2f}, 후보 {r['nq'][1][0]}")
    if not (run and tg):
        if not tg:
            print("대상 문항이 0개라 파일을 만들지 않는다.")
        return
    out = [{"id": ref["id"], "question": ref["question"], "contexts": [p["text"][:500] for p in r["new"]] if r["new"] is not None else list(ref["contexts"])} for r, ref in zip(C, r133)]
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(out)}문항, 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])}) | run133과 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r133))}")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run133", "모델": Q.MODEL, "변경": "run133에 Haiku 5.5 추가 재호출 2회(4·5회차)의 근거 추출을 더함(강사 고지 대상)",
                                               "명령": "python -m eval.v3_quote2 ask --split contest --round 4 / --round 5 → python -m eval.v3_quote2 eval134 --run " + run, "호출 기록": "runs/quote/contest_r4.json, contest_r5.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


SYSTEM2 = """너는 한국 보험약관에서 질문의 근거 문장을 찾는 심사관이다.
질문 하나와 약관 본문 하나가 주어진다. 본문 첫 줄의 [ ]는 그 본문이 속한 특약 > 관 > 조 위치다.
이 본문에 질문에 답하는 근거 문장이 있으면 그 문장을 한 글자도 바꾸지 말고 그대로 적어라. 한두 문장만 적는다. 없으면 '없음'이라고 적는다.
출력은 JSON 한 줄만: {"인용": "문장"}  (없으면 {"인용": "없음"})"""


def run133_state():
    C, _, _ = state("contest")
    plan(C, "contest")
    for r in C:
        if r["new"] is not None:
            r["cur"], r["contig"] = r["new"], False
    return C


def slot2_chunks(r):
    """run133의 2위 칸을 이루는 원래 후보 청크들(2위 칸 글자의 40% 이상이 그 후보의 500자 본문에 있는 것). 안전망 칸처럼 원문 후보가 없으면 빈 목록."""
    from eval.judge import bigrams
    g = bigrams(r["cur"][1]["text"])
    tot = sum(g.values()) or 1
    out = []
    for ci, _ in r["cands"]:
        if ci is None:
            continue
        b = bigrams(PF.body_text(ci))
        if sum(min(n, b[k]) for k, n in g.items()) / tot >= 0.4:
            out.append(ci)
    return out


def cmd_second(run):
    """2위 칸 단독 확인: 질문 + run133 2위 칸의 후보 본문 하나만 주고 근거 문장이 있는지 묻는다(Haiku 5.5, 상한 $0.5)."""
    import re
    import anthropic
    from dotenv import dotenv_values
    from eval.make_run01 import check_format
    C = run133_state()
    r133 = json.loads((CONTEST / "runs/run133/submission_run133.json").read_text(encoding="utf-8"))["results"]
    assert all([p["text"][:500] for p in r["cur"]] == ref["contexts"] for r, ref in zip(C, r133)), "run133 구성이 파일과 다르다"
    jobs = [(r, ci) for r in C for ci in slot2_chunks(r)]
    f = QDIR / "contest_second.json"
    store = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    prompt = lambda r, ci: "질문: " + r["q"] + "\n\n본문\n" + Q.readable(ci)  # noqa: E731
    todo = [(r, ci) for r, ci in jobs if f"{r['key']}|{ci}" not in store or store[f"{r['key']}|{ci}"]["stop"] != "end_turn"]
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    spent = sum((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for v in store.values())
    if todo:
        smp = todo[:: max(1, len(todo) // 5)][:5]
        tk = statistics.mean(client.messages.count_tokens(model=Q.MODEL, system=SYSTEM2, messages=[{"role": "user", "content": prompt(r, ci)}]).input_tokens for r, ci in smp)
        est = len(todo) * (tk * Q.PRICE_IN + 900 * Q.PRICE_OUT) / 1e6
        print(f"[2위 칸 단독] 대상 문항 {len({r['key'] for r, _ in jobs})}/250 (2위 칸이 안전망 등 원문 후보가 아닌 문항 제외), 예상 호출 {len(todo)}건, 입력 평균 {tk:.0f}토큰, 예상 비용 ${est:.3f} | 지금까지 ${spent:.3f} | 상한 $0.5", flush=True)
        if spent + est > 0.5:
            print("상한을 넘을 것 같아 호출하지 않는다.")
            return

    def one(x):
        r, ci = x
        p = prompt(r, ci)
        err = ""
        for attempt in range(4):
            try:
                m = client.messages.create(model=Q.MODEL, max_tokens=2500, system=SYSTEM2, messages=[{"role": "user", "content": p}])
                return f"{r['key']}|{ci}", {"model": Q.MODEL, "prompt": p, "response": "".join(b.text for b in m.content if b.type == "text"), "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]
                time.sleep(2 * (attempt + 1))
        return f"{r['key']}|{ci}", {"model": Q.MODEL, "prompt": p, "response": "", "in": 0, "out": 0, "stop": "error: " + err}
    with ThreadPoolExecutor(4) as ex:
        for n, (k, v) in enumerate(ex.map(one, todo), 1):
            store[k] = v
            if n % 50 == 0 or n == len(todo):
                f.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    (QDIR / "prompt_second.json").write_text(json.dumps({"model": Q.MODEL, "max_tokens": 2500, "system": SYSTEM2, "user": "질문: <질문>\\n\\n본문\\n<위계 접두어 + 원문 본문 500자>"}, ensure_ascii=False, indent=1), encoding="utf-8")
    cost = sum((v["in"] * Q.PRICE_IN + v["out"] * Q.PRICE_OUT) / 1e6 for v in store.values())
    none = quoted = inside = 0
    bad = sum(v["stop"] != "end_turn" for v in store.values())
    for r in C:
        r["nq"] = None
    qs = set()
    for r, ci in jobs:
        resp = store.get(f"{r['key']}|{ci}", {}).get("response", "")
        m = re.search(r"\{.*\}", resp, re.S)
        quote = ""
        if m:
            try:
                quote = str(json.loads(m.group(0)).get("인용", "")).strip()
            except Exception:  # noqa: BLE001
                quote = ""
        if not quote or quote == "없음":
            none += 1
            continue
        quoted += 1
        qs.add(r["key"])
        k = [c for c, _ in r["cands"]].index(ci)
        loc = Q.find_quote(r, k + 1, quote)
        if loc is None:
            continue
        cv = coverage(T[loc[0]:loc[1]], r["cur"][0]["text"])
        if cv >= 0.9:
            inside += 1
        elif r["nq"] is None or cv < r["nq"][0]:
            r["nq"] = (cv, (k + 1, quote), loc)
    outside = sum(r["nq"] is not None for r in C)
    print(f"호출 기록 {len(store)}건(정상 종료가 아닌 응답 {bad}) | '없음' {none}건, 인용을 낸 호출 {quoted}건(문항으로는 {len(qs)}) | 인용이 run133 1위 칸 안 {inside}건, 밖인 문항 {outside}개 | 비용 ${cost:.3f}")
    if outside == 0:
        print("밖인 문항이 0개라 파일을 만들지 않는다.")
        return
    if outside > 8:
        print("밖인 문항이 9개 이상이라 파일을 만들지 않는다.")
        return
    if not run:
        return
    n1, n2 = plan(C, "contest")
    out = [{"id": ref["id"], "question": ref["question"], "contexts": [p["text"][:500] for p in r["new"]] if r["new"] is not None else list(ref["contexts"])} for r, ref in zip(C, r133)]
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{run}: 경우 1 {n1}문항, 경우 2 {n2}문항 | 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(out)}문항, 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])}) | run133과 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r133))}")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run133", "모델": Q.MODEL, "변경": "run133의 2위 칸 후보 본문만 주고 근거 문장 유무를 물어(Haiku 5.5), 인용이 1위 칸 밖인 문항에 그 인용을 1위 칸에 더함(강사 고지 대상)",
                                               "명령": "python -m eval.v3_quote2 second --run " + run, "호출 기록": "runs/quote/contest_second.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ask", "eval", "eval134", "second"])
    ap.add_argument("--split", choices=["synth", "contest"], default="synth")
    ap.add_argument("--round", type=int, choices=[2, 3, 4, 5], default=2)
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.cmd == "ask":
        cmd_ask(a.split, a.round)
    elif a.cmd == "eval134":
        cmd_eval134(a.run)
    elif a.cmd == "second":
        cmd_second(a.run)
    else:
        cmd_eval(a.run)


if __name__ == "__main__":
    main()
