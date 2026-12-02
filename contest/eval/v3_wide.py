"""넓은 문맥 채점과 5위 칸 실험. 기준 = run106(run99 순위 + 공백·ASCII 문장부호 제거 본문). 위계 접두어는 고치기 전 것(chunks_meta.json). seed 42, API 없음.
넓은 문맥 입력 = 위계 접두어 + 제출 passage와 같은 범위의 원문(공백·문장부호를 지우지 않음). 512토큰을 넘으면 앞뒤 확장 부분을 균등하게 줄인다.
  python -m eval.v3_wide a [--run run112]        # A: 특약 제한 안전망(GPU 불필요). 5위를 '제한 없이 본 nano 1위'로
  python -m eval.v3_wide score                   # 넓은 문맥 채점(nano·base): nano 1위, base 1위, run106 2위 + B 후보
  python -m eval.v3_wide w [--rule w1|w2 --run run113]   # W1·W2
  python -m eval.v3_wide b [--run run114]        # B: 넓은 문맥 순위 합으로 5위 칸 고르기
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B  # noqa: E402
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext, clean_text  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.v3_pathfix import five, np_body, prep  # noqa: E402
from eval.v3_r75 import fill_piece, t_np  # noqa: E402
from eval.windows import _doc  # noqa: E402

MODELS = {"nano": ("nlpai-lab/KURE-Reranker-nano", False, 16), "base": ("nlpai-lab/KURE-Reranker-base", True, 4)}
MAXTOK = 512


def raw_parts(ci):
    """제출 passage(run106 방식)와 같은 범위의 원문을 (앞 확장, 청크, 뒤 확장)으로."""
    st = _doc()
    s, e = st["spans"][ci]
    doc = st["doc"]
    cur, left, right = clean_ext(doc[s:e]), clean_ext(doc[max(0, s - 5000):s]), clean_ext(doc[e:e + 5000])
    tc, tl, tr = t_np(cur), t_np(left), t_np(right)
    need = 500 - len(tc)
    if need <= 0:
        return "", cur, ""
    f = min(need // 2, len(tl))
    b = min(need - f, len(tr))
    f = min(need - b, len(tl))
    i = len(left)
    while i > 0 and len(t_np(left[i:])) < f:
        i -= 1
    j = 0
    while j < len(right) and len(t_np(right[:j])) < b:
        j += 1
    return left[i:], cur, right[:j]


def collect(split):
    R = []
    for key, q, it, rows, top, bsc in prep(split, False):
        b_order = B.by_score(q, top, bsc)
        t5 = five(q, rows, B.arrange_c(q, top, bsc), None)
        bod = [np_body(t) for t in t5]
        gn, gb = B.zgap([p["score"] for p in top]), B.zgap(bsc)
        R.append(dict(key=key, q=q, it=it, rows=rows, top=top, b_order=b_order, b5=[b for b, _ in bod], src=[c for _, c in bod], n1=top[0]["ci"], b1=b_order[0]["ci"], gap=max(gn, gb)))
    return R


def b_cands(r):
    """B 후보: 5칸에 없는 후보 중 nano 순위 5~10위와 base 순위 1~5위."""
    inside = set(c for c in r["src"] if c is not None)
    out = []
    for p in r["top"][4:10] + r["b_order"][:5]:
        if p["ci"] not in inside and p["ci"] not in out:
            out.append(p["ci"])
    return out


def cmd_score():
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    jobs = {}
    for split in ("synth", "contest"):
        R = collect(split)
        jobs[split] = [(r["key"], r["q"], c) for r in R for c in dict.fromkeys([r["n1"], r["b1"], r["src"][1]] + b_cands(r)) if c is not None]
    for m, (name, half, bs) in MODELS.items():
        ce = CrossEncoder(name, device="cuda", max_length=MAXTOK, **({"model_kwargs": {"torch_dtype": torch.float16}} if half else {}))
        tok = ce.tokenizer
        for split in ("synth", "contest"):
            f = B.V2 / f"wide_{m}_{split}.json"
            s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs[split]) if f"{k}|{ci}" not in s]
            cut, pairs = 0, []
            from eval.v3_pathfix import body_text
            for k, q, ci in todo:
                # 넓은 문맥 = 제출 passage(run99 방식: 원문 그대로 500자) 그대로. 512토큰을 넘으면 앞뒤를 같은 비율로 줄인다.
                body = body_text(ci)
                pre = _prefix(B.META[ci], "path")
                was, cut_n = False, 0
                while True:
                    d = pre + (body[cut_n:len(body) - cut_n] if cut_n else body)
                    if len(tok(q, d)["input_ids"]) <= MAXTOK or len(body) - 2 * cut_n < 100:
                        break
                    was, cut_n = True, cut_n + 10
                cut += was
                pairs.append((q, d))
            t0 = time.time()
            for b in range(0, len(pairs), 800):
                sc = ce.predict(pairs[b:b + 800], batch_size=bs, show_progress_bar=False)
                for (k, _, ci), x in zip(todo[b:b + 800], sc):
                    s[f"{k}|{ci}"] = float(x)
                f.write_text(json.dumps(s), encoding="utf-8")
            print(f"[{m}] {split}: 넓은 문맥 {len(pairs)}쌍 채점 ({time.time() - t0:.0f}초) | 512토큰을 넘어 앞뒤를 줄인 쌍 {cut}", flush=True)
        del ce
        torch.cuda.empty_cache()
    print("WIDE SCORE DONE", flush=True)


def wide(split):
    return {m: json.loads((B.V2 / f"wide_{m}_{split}.json").read_text(encoding="utf-8")) for m in MODELS}


def metrics(d):
    n = len(d)
    return sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n


def swappable(r):
    a, b = r["src"][0], r["src"][1]
    if a is None or b is None or a == b:
        return False
    return {a, b} == {r["n1"], r["b1"]} if r["n1"] != r["b1"] else True


def decide(R, W, rule, thr):
    out = {}
    for r in R:
        differ = r["n1"] != r["b1"]
        cond = swappable(r) and (differ or (rule == "w2" and r["gap"] < thr))
        if not cond:
            out[r["key"]] = False
            continue
        a, b = r["src"][0], r["src"][1]
        out[r["key"]] = all(W[m][f"{r['key']}|{b}"] > W[m][f"{r['key']}|{a}"] for m in MODELS)
    return out


def write_sub(run, C, ctx_of, note):
    from eval.make_run01 import check_format
    from eval.v3_pathfix import BODY, REF
    r106 = json.loads((CONTEST / f"runs/{REF[BODY['mode']]}/submission_{REF[BODY['mode']]}.json").read_text(encoding="utf-8"))["results"]
    out = []
    for r, ref in zip(C, r106):
        assert r["key"] == ref["id"] and ref["contexts"] == [b["text"] for b in r["b5"]], "기준 구성이 기준 파일과 다르다"
        out.append({"id": ref["id"], "question": ref["question"], "contexts": ctx_of(r, list(ref["contexts"]))})
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run106과 1위가 다른 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r106))}, 5칸이 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r106))}")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": REF[BODY["mode"]], "변경": note, "명령": "python -m eval.v3_wide " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def cmd_w(rule, run):
    ranges = load_clause_ranges()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    R, W = collect("synth"), wide("synth")
    thr = sorted(r["gap"] for r in R)[int(len(R) * 0.2)]
    base = {r["key"]: rank(r["it"], r["b5"]) for r in R}
    one = dict(n=0, c=0, nano=0, base=0, agree=0, agree_n=0)
    for r in R:
        if r["n1"] != r["b1"] and swappable(r):
            o1, o2 = passage_ok(r["it"], r["b5"][0], ranges), passage_ok(r["it"], r["b5"][1], ranges)
            if o1 != o2:
                a, b = r["src"][0], r["src"][1]
                pick = {m: W[m][f"{r['key']}|{b}"] > W[m][f"{r['key']}|{a}"] for m in MODELS}  # True = 2위 쪽
                one["n"] += 1
                one["c"] += o1
                for m in MODELS:
                    one[m] += (o2 if pick[m] else o1)
                if pick["nano"] == pick["base"]:
                    one["agree_n"] += 1
                    one["agree"] += (o2 if pick["nano"] else o1)
    print(f"synth {len(R)}문항, 기준 run106 설정: Hit@1 {metrics(base)[0]:.3f} / Hit@5 {metrics(base)[1]:.3f} / MRR@5 {metrics(base)[2]:.4f} | W2 문턱값 {thr:.3f}")
    print(f"한쪽만 정답인 {one['n']}문항에서 맞는 쪽을 고른 수: 배치 c {one['c']} | nano 넓은 문맥만 {one['nano']} | base 넓은 문맥만 {one['base']} | 두 모델이 일치한 {one['agree_n']}문항 중 {one['agree']}")
    C, WC = collect("contest"), wide("contest")
    for rl in ("w1", "w2"):
        sw = decide(R, W, rl, thr)
        new = {r["key"]: rank(r["it"], ([r["b5"][1], r["b5"][0]] + r["b5"][2:]) if sw[r["key"]] else r["b5"]) for r in R}
        fix = sum(new[k] == 1 and base[k] != 1 for k in base)
        brk = sum(base[k] == 1 and new[k] != 1 for k in base)
        ok = fix >= 2 * brk and fix - brk >= 2
        swc = decide(C, WC, rl, thr)
        print(f"{rl.upper()}: 맞바꾼 문항 {sum(sw.values())} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {metrics(new)[0]:.3f} / MRR@5 {metrics(new)[2]:.4f} | {'기준 충족' if ok else '기각'}"
              f" | 대회 질문에서 1위가 바뀌는 문항 {sum(swc.values())} | 바뀐 문항: " + (", ".join(f"{k} {base[k]}→{new[k]}" for k in base if base[k] != new[k]) or "없음"), flush=True)
        if run and rule == rl:
            write_sub(run, C, lambda r, c: ([c[1], c[0]] + c[2:]) if swc[r["key"]] else c, f"넓은 문맥 점수 규칙 {rl.upper()}로 1·2위 맞바꿈")


def body_of(ci, page):
    from eval.v3_pathfix import body_text
    return {"text": body_text(ci), "page": page}


def cmd_a(run):
    ranges = load_clause_ranges()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731

    def targets(R):
        out = {}
        for r in R:
            if detect_fuzzy(r["q"]):
                free1 = max(r["rows"], key=lambda p: p["score"])
                if free1["ci"] not in r["src"]:
                    out[r["key"]] = free1
        return out
    R = collect("synth")
    det = [r for r in R if detect_fuzzy(r["q"])]
    outside = [r for r in det if not any(s["start"] <= int(r["it"]["page"]) <= s["end"] for s in detect_fuzzy(r["q"]))]
    tg = targets(R)
    old = {r["key"]: rank(r["it"], r["b5"]) for r in R}
    new = {r["key"]: rank(r["it"], r["b5"][:4] + [body_of(tg[r["key"]]["ci"], tg[r["key"]]["page"])]) if r["key"] in tg else old[r["key"]] for r in R}
    print(f"synth {len(R)}문항: 특약 이름 제한이 걸린 문항 {len(det)}, 그중 정답 쪽이 제한 범위 밖인 문항 {len(outside)} ({', '.join(r['key'] for r in outside) or '없음'})"
          f" | '제한 없이 본 nano 1위'가 5칸에 없는 문항 {len(tg)} → 5위를 그것으로 바꾸면 Hit@5 {metrics(old)[1]:.3f} → {metrics(new)[1]:.3f}, 5위 밖→안 {sum(old[k] is None and new[k] is not None for k in old)} / 안→밖 {sum(old[k] is not None and new[k] is None for k in old)}")
    C = collect("contest")
    detc = [r for r in C if detect_fuzzy(r["q"])]
    tc = targets(C)
    print(f"대회 질문 250개: 특약 이름 제한이 걸린 문항 {len(detc)}, 그중 '제한 없이 본 nano 전체 재순위 1위'가 5칸에 없는 문항 {len(tc)} ({', '.join(tc) or '없음'})")
    if run and tc:
        write_sub(run, C, lambda r, c: (c[:4] + [body_of(tc[r["key"]]["ci"], 0)["text"]]) if r["key"] in tc else c, "특약 이름 제한이 걸린 문항 중 '제한 없이 본 nano 1위'가 5칸에 없으면 5위를 그것으로 바꿈")


def cmd_b(run):
    ranges = load_clause_ranges()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731

    def choose(R, W):
        out = {}
        for r in R:
            cs = b_cands(r)
            if not cs:
                continue
            rk = {c: 0 for c in cs}
            for m in MODELS:
                for i, c in enumerate(sorted(cs, key=lambda c: -W[m][f"{r['key']}|{c}"])):
                    rk[c] += i
            out[r["key"]] = min(cs, key=lambda c: (rk[c], cs.index(c)))
        return out
    R, W = collect("synth"), wide("synth")
    ch = choose(R, W)
    page = {i: c["page"] for i, c in enumerate(B.CHUNKS)}
    old = {r["key"]: rank(r["it"], r["b5"]) for r in R}
    new = {r["key"]: rank(r["it"], r["b5"][:4] + [body_of(ch[r["key"]], page[ch[r["key"]]])]) if r["key"] in ch else old[r["key"]] for r in R}
    print(f"synth {len(R)}문항: 5위를 넓은 문맥 순위 합이 가장 좋은 후보로 바꾼 문항 {sum(1 for r in R if r['key'] in ch and ch[r['key']] != r['src'][4])} | Hit@5 {metrics(old)[1]:.3f} → {metrics(new)[1]:.3f} / MRR@5 {metrics(old)[2]:.4f} → {metrics(new)[2]:.4f}"
          f" | 5위 밖→안 {sum(old[k] is None and new[k] is not None for k in old)} / 안→밖 {sum(old[k] is not None and new[k] is None for k in old)}")
    for r in R:
        if old[r["key"]] is None or old[r["key"]] != new[r["key"]]:
            cs = b_cands(r)
            okc = [c for c in cs if passage_ok(r["it"], body_of(c, page[c]), ranges)]
            print(f"  {r['key']}: 정답 순위 {old[r['key']]} → {new[r['key']]} | B 후보 {len(cs)}개 중 정답 후보 {len(okc)}개")
    C, WC = collect("contest"), wide("contest")
    cc = choose(C, WC)
    print(f"대회 질문 250개: 5위가 바뀌는 문항 {sum(1 for r in C if r['key'] in cc and cc[r['key']] != r['src'][4])}")
    if run:
        write_sub(run, C, lambda r, c: (c[:4] + [body_of(cc[r["key"]], 0)["text"]]) if r["key"] in cc else c, "5위 칸을 넓은 문맥 점수(nano·base 순위 합)가 가장 좋은 후보로 바꿈")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["a", "score", "w", "b"])
    ap.add_argument("--rule", choices=["w1", "w2"])
    ap.add_argument("--run")
    a = ap.parse_args()
    {"a": lambda: cmd_a(a.run), "score": cmd_score, "w": lambda: cmd_w(a.rule, a.run), "b": lambda: cmd_b(a.run)}[a.cmd]()


if __name__ == "__main__":
    main()
