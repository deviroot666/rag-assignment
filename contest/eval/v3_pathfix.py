"""고친 위계 위치(eval/chunks_meta_v2.json, `python -m eval.path_fix`)로 재순위를 다시 만든다. 기준 = run106(run99 순위 + 공백·ASCII 문장부호 제거 본문).
 1) 위치가 바뀐 청크만 nano로 다시 채점(입력 = 새 접두어 + 확장 정리한 청크 500자, run68과 같은 형식) → runs/v2/pathfix_nano_<split>.json. 나머지 청크는 run68 점수 그대로.
 2) 그 점수로 특약 이름 제한 상위 20개를 다시 고르고, base 점수는 위치가 바뀐 청크만 새 접두어로 다시 채점(runs/v2/pathfix_base_<split>.json), 배치 c.
 3) synth: nano 단독 Hit@1, run106 설정 대비 고침/깸, 한쪽만 정답인 문항에서 배치 c가 맞게 고른 수. 대회: run106과 1위·5칸이 달라진 문항 수.
 --slot5 nano  5위 칸에 임베딩 1위 대신 다음 순위 후보를 넣는다(옛 위치 기준 run106 순위에도 --old 로 적용 가능).
seed 42, API 없음. 사용: python -m eval.v3_pathfix score | python -m eval.v3_pathfix eval [--run run109] [--old] [--slot5 nano]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402
from eval.v3_r75 import fill_piece, src_of, t_np  # noqa: E402

META2 = json.loads((HERE / "chunks_meta_v2.json").read_text(encoding="utf-8"))
CH = sorted(json.loads((HERE / "path_fix_changed.json").read_text(encoding="utf-8")))
CHS = set(CH)
KIND = {ci: ("부표·별첨" if META2[ci]["why"] == "경계" else "목차" if META2[ci]["why"] == "목차" else "조 범위") for ci in CH}
USE = set(CH)  # 새 위치를 적용할 청크(--kind로 종류 하나만 적용할 수 있다)


def _store(name, split):
    f = B.V2 / f"pathfix_{name}_{split}.json"
    return f, (json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})


def cmd_score():
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
    docs = [_prefix(META2[ci], "path") + clean_ext(B.CHUNKS[ci]["text"][:500]).strip() for ci in CH]  # run68 전체 청크 채점과 같은 입력 형식
    for split in ("synth", "contest"):
        f, s = _store("nano", split)
        qs = B.load_questions(split, "run68")
        if split == "synth" and not s:  # 채점 함수 검증: 옛 접두어로 다시 채점해 저장된 run68 점수와 비교
            key, q, _, rows = qs[0]
            old_meta = B.META
            got = ce.predict([(q, _prefix(old_meta[ci], "path") + clean_ext(B.CHUNKS[ci]["text"][:500]).strip()) for ci in CH[:20]], batch_size=16, show_progress_bar=False)
            print(f"채점 함수 검증: 옛 접두어 재채점과 저장 점수의 최대 차이 {max(abs(float(x) - rows[ci]['score']) for x, ci in zip(got, CH[:20])):.4f}", flush=True)
        t0 = time.time()
        for n, (key, q, _, _) in enumerate(qs, 1):
            if key not in s:
                s[key] = [float(x) for x in ce.predict([(q, d) for d in docs], batch_size=16, show_progress_bar=False)]
            if n % 10 == 0 or n == len(qs):
                f.write_text(json.dumps(s), encoding="utf-8")
                print(f"  [{split}] nano {n}/{len(qs)} ({time.time() - t0:.0f}초)", flush=True)
    print("SCORE DONE", flush=True)


def base_both(split, aux, old_jobs, new_jobs):
    """base 점수를 모델 한 번만 올려서 채운다(두 번 올리면 6GB를 넘어 멈춘다).
    old_jobs: 옛 접두어 점수가 없는 쌍 → aux 저장소(runs/v2/base_<split>.json). new_jobs: 위치가 바뀐 청크의 새 접두어 점수 → pathfix_base_<split>.json"""
    f, s = _store("base", split)
    so = aux.store["base"]
    t_old = [(k, q, ci) for k, q, ci in dict.fromkeys(old_jobs) if f"{k}|{ci}" not in so]
    t_new = [(k, q, ci) for k, q, ci in dict.fromkeys(new_jobs) if f"{k}|{ci}" not in s]
    if t_old or t_new:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        print(f"[base] 채점할 쌍: 옛 접두어 {len(t_old)}개, 새 접두어 {len(t_new)}개 ({split})", flush=True)
        ce = CrossEncoder("nlpai-lab/KURE-Reranker-base", device="cuda", max_length=600, model_kwargs={"torch_dtype": torch.float16})
        t0 = time.time()
        for todo, meta, store, path in ((t_old, B.META, so, B.V2 / f"base_{split}.json"), (t_new, META2, s, f)):
            for b in range(0, len(todo), 400):
                part = todo[b:b + 400]
                sc = ce.predict([(q, _prefix(meta[ci], "path") + clean_ext(B.CHUNKS[ci]["text"][:500]).strip()) for _, q, ci in part], batch_size=4, show_progress_bar=False)
                for (k, _, ci), x in zip(part, sc):
                    store[f"{k}|{ci}"] = float(x)
                path.write_text(json.dumps(store), encoding="utf-8")
                print(f"  {min(b + 400, len(todo))}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
        del ce
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return s


def prep(split, new):
    """[키, 질문, 문항, rows, top, bsc]. new=False면 run99 순위(옛 위치)."""
    aux = B.Aux(split)
    _, nn = _store("nano", split)
    P = []
    for key, q, it, rows in B.load_questions(split, "run68"):
        if new:
            rows = [dict(p) for p in rows]
            for ci, x in zip(CH, nn[key]):
                if ci in USE:
                    rows[ci]["score"] = x
        top = B.by_score(q, rows, [p["score"] for p in rows], k=B.K)
        P.append([key, q, it, rows, top])
    bn = base_both(split, aux, [(key, q, p["ci"]) for key, q, _, _, top in P for p in top if not (new and p["ci"] in USE)],
                   [(key, q, p["ci"]) for key, q, _, _, top in P for p in top if new and p["ci"] in USE])
    for pr in P:
        pr.append([bn[f"{pr[0]}|{p['ci']}"] if (new and p["ci"] in USE) else aux.get("base", pr[0], p["ci"]) for p in pr[4]])
    return P


_body = {}
BODY = {"mode": "max"}  # max = 원문 그대로 500자(run99 방식, 2026-12-02부터 기본) / np = 공백·ASCII 문장부호 제거(run106 방식, 따로 요청할 때만)
REF = {"max": "run99", "np": "run106"}


def body_text(ci):
    from eval.v3_len import fill_max
    k = (BODY["mode"], ci)
    if k not in _body:
        _body[k] = fill_piece({"ci": ci}, t_np) if BODY["mode"] == "np" else fill_max({"ci": ci})
    return _body[k]


def np_body(t):
    """passage t의 원문 청크를 찾아 현재 본문 방식으로 다시 만든다. (이름은 예전 그대로 둠)"""
    ci = src_of(t)
    if ci is None:
        return t, None
    return {"text": body_text(ci), "page": t["page"]}, ci


def five(q, rows, order, slot5):
    e1 = min(rows, key=lambda p: p["emb"])
    if slot5 == "nano":
        return select5(q, order, "base")
    return select5(q, order, "emb1", emb_top={"text": e1["text"], "page": e1["page"]})


def build(split, new, slot5=None):
    out = []
    for key, q, it, rows, top, bsc in prep(split, new):
        b1 = B.by_score(q, top, bsc)[0]
        t5 = five(q, rows, B.arrange_c(q, top, bsc), slot5)
        t5n = five(q, rows, top, slot5)
        bod = [np_body(t) for t in t5]
        out.append(dict(key=key, q=q, it=it, b5=[b for b, _ in bod], src=[c for _, c in bod], alone=[np_body(t)[0] for t in t5n], n1=top[0]["ci"], b1=b1["ci"]))
    return out


def cmd_eval(run, old_only, slot5):
    ranges = load_clause_ranges()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    base = build("synth", False)
    new = build("synth", not old_only, slot5)
    n = len(base)
    m3 = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    r0 = {r["key"]: rank(r["it"], r["b5"]) for r in base}
    r1 = {r["key"]: rank(r["it"], r["b5"]) for r in new}
    a0 = {r["key"]: rank(r["it"], r["alone"]) for r in base}
    a1 = {r["key"]: rank(r["it"], r["alone"]) for r in new}

    def one_sided(R):
        one = right = 0
        for r in R:
            if r["n1"] != r["b1"] and None not in r["src"][:2] and {r["src"][0], r["src"][1]} == {r["n1"], r["b1"]}:
                o1, o2 = passage_ok(r["it"], r["b5"][0], ranges), passage_ok(r["it"], r["b5"][1], ranges)
                if o1 != o2:
                    one += 1
                    right += o1
        return one, right
    fix = sum(r1[k] == 1 and r0[k] != 1 for k in r0)
    brk = sum(r0[k] == 1 and r1[k] != 1 for k in r0)
    print(f"synth {n}문항 | 설정: {'옛 위치' if old_only else '고친 위치'}{', 5위 칸 = 다음 순위 후보' if slot5 else ''}")
    print(f"nano 단독: Hit@1 {m3(a0)[0]:.3f} → {m3(a1)[0]:.3f} / MRR@5 {m3(a0)[2]:.4f} → {m3(a1)[2]:.4f} (고침 {sum(a1[k] == 1 and a0[k] != 1 for k in a0)} / 깸 {sum(a0[k] == 1 and a1[k] != 1 for k in a0)})")
    print("기준(run99 순위, 본문 " + BODY["mode"] + f") 설정: Hit@1 {m3(r0)[0]:.3f} / Hit@5 {m3(r0)[1]:.3f} / MRR@5 {m3(r0)[2]:.4f} → Hit@1 {m3(r1)[0]:.3f} / Hit@5 {m3(r1)[1]:.3f} / MRR@5 {m3(r1)[2]:.4f} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}"
          f" | 5위 밖→안 {sum(r0[k] is None and r1[k] is not None for k in r0)} / 안→밖 {sum(r0[k] is not None and r1[k] is None for k in r0)}")
    print("  바뀐 문항: " + (", ".join(f"{k} {r0[k]}→{r1[k]}" for k in r0 if r0[k] != r1[k]) or "없음"))
    o0, o1 = one_sided(base), one_sided(new)
    print(f"한쪽만 정답인 문항에서 배치 c가 맞게 고른 수: {o0[1]}/{o0[0]} → {o1[1]}/{o1[0]}", flush=True)
    C0 = build("contest", False)
    C1 = build("contest", not old_only, slot5)
    d1 = sum(x["src"][0] != y["src"][0] for x, y in zip(C0, C1))
    d5 = sum(x["src"] != y["src"] for x, y in zip(C0, C1))
    print(f"대회 질문 250개: 기준과 1위가 달라진 문항 {d1}, 5칸 구성이 달라진 문항 {d5}", flush=True)
    if run:
        from eval.make_run01 import check_format
        r106 = json.loads((CONTEST / f"runs/{REF[BODY['mode']]}/submission_{REF[BODY['mode']]}.json").read_text(encoding="utf-8"))["results"]
        same = all(r["contexts"] == [b["text"] for b in c["b5"]] for r, c in zip(r106, C0))
        out = [{"id": c["key"], "question": c["q"], "contexts": [b["text"][:500] for b in c["b5"]]} for c in C1]
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 옛 위치 구성이 기준 파일({REF[BODY['mode']]})과 같은가: {same} | 기준과 본문이 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r106))}")
        (d / "config.json").write_text(json.dumps({"run": run, "기준": REF[BODY["mode"]], "본문": BODY["mode"], "변경": ("위계 위치 수정(chunks_meta_v2) 후 nano·base 재채점" if not old_only else "순위는 run106") + (", 5위 칸에 임베딩 1위 대신 다음 순위 후보" if slot5 else ""),
                                                   "명령": "python -m eval.path_fix && python -m eval.v3_pathfix score && python -m eval.v3_pathfix " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "eval"])
    ap.add_argument("--run")
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--slot5", choices=["nano"])
    ap.add_argument("--body", choices=["max", "np"], default="max")
    ap.add_argument("--skip-kind", choices=["부표·별첨", "조 범위", "목차"], help="이 종류만 옛 위치로 두고 나머지 종류에 새 위치를 적용")
    ap.add_argument("--kind", choices=["부표·별첨", "조 범위", "목차"], help="이 종류의 청크에만 새 위치를 적용(종류별 효과 분리)")
    a = ap.parse_args()
    BODY["mode"] = a.body
    if a.kind:
        USE.intersection_update({ci for ci in CH if KIND[ci] == a.kind})
        print(f"[--kind {a.kind}] 새 위치를 적용하는 청크 {len(USE)}개")
    if a.skip_kind:
        USE.difference_update({ci for ci in CH if KIND[ci] == a.skip_kind})
        print(f"[--skip-kind {a.skip_kind}] 새 위치를 적용하는 청크 {len(USE)}개")
    if a.cmd == "score":
        cmd_score()
    else:
        cmd_eval(a.run, a.old, a.slot5)


if __name__ == "__main__":
    main()
