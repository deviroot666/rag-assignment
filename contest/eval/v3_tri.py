"""배치 c에 세 번째 모델을 더하는 실험. 기준 = run99 설정(전체 청크 nano 점수 run68 → 특약 이름 제한 상위 20개 → KURE-base → 배치 c → 500자 채움).
세 번째 모델은 nano 상위 20개만 채점한다(입력 = 위계 접두어 + 확장 정리한 청크 500자, base와 같음). 점수는 runs/v2/tri_<모델>_<split>.json에 저장. seed 42, API 없음.
  (가) 세 모델 중 표준화한 1·2위 점수 차가 가장 큰 모델의 1위를 1위로. 2·3위는 나머지 모델의 1위(점수 차 큰 순), 이후 앞선 모델의 순서.
  (나) 2개 이상 모델의 1위가 같은 구역(같은 청크 또는 이웃 청크)이면 그것(같은 청크 표가 많은 쪽, 동수면 점수 차 큰 모델), 아니면 (가).
사용: python -m eval.v3_tri --models bge bgeko mmarco q06        # synth 표
      python -m eval.v3_tri --models bge --rule b --run run106    # 대회 파일(run99 기준, 500자 채움)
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
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402

NAMES = {"bge": "BAAI/bge-reranker-v2-m3", "bgeko": "dragonkue/bge-reranker-v2-m3-ko", "mmarco": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
         "q06": "Qwen/Qwen3-Reranker-0.6B", "q4b": "Qwen/Qwen3-Reranker-4B",
         "gte": "Alibaba-NLP/gte-multilingual-reranker-base", "jina": "jinaai/jina-reranker-v2-base-multilingual"}
REMOTE = {"gte", "jina"}  # 모델 저장소의 자체 코드가 필요(trust_remote_code). gte: Apache-2.0, jina: CC-BY-NC-4.0(비상업)


def doc_of(ci):
    return _prefix(B.META[ci], "path") + clean_ext(B.CHUNKS[ci]["text"][:500]).strip()


def scores_for(model, split, jobs):
    """jobs [(키, 질문, ci)] → 저장소 dict. 없는 쌍만 GPU로 계산."""
    f = B.V2 / f"tri_{model}_{split}.json"
    s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs) if f"{k}|{ci}" not in s]
    if not todo:
        return s
    import torch
    torch.manual_seed(42)
    print(f"[{model}] 새로 채점할 쌍 {len(todo)}개 ({split})", flush=True)
    t0 = time.time()
    if model == "q4b":
        from eval.v3_judge4b import make_scorer
        fn = make_scorer(NAMES[model], True)
        step = 100
    else:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(NAMES[model], device="cuda", max_length=600 if model == "q06" else 512, model_kwargs={"torch_dtype": torch.float16},
                          **({"trust_remote_code": True} if model in REMOTE else {}))
        fn = lambda pairs: [float(x) for x in ce.predict(pairs, batch_size=8, show_progress_bar=False)]  # noqa: E731
        step = 800
    for b in range(0, len(todo), step):
        part = todo[b:b + step]
        for (k, _, ci), x in zip(part, fn([(q, doc_of(ci)) for _, q, ci in part])):
            s[f"{k}|{ci}"] = float(x)
        f.write_text(json.dumps(s), encoding="utf-8")
        print(f"  {min(b + step, len(todo))}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
    del fn
    torch.cuda.empty_cache()
    return s


def prep(split):
    aux = B.Aux(split)
    P = []
    for key, q, it, rows in B.load_questions(split, "run68"):
        top = B.by_score(q, rows, [p["score"] for p in rows], k=B.K)
        P.append([key, q, it, rows, top])
    aux.ensure("base", [(key, q, p["ci"]) for key, q, _, _, top in P for p in top])
    for pr in P:
        pr.append([aux.get("base", pr[0], p["ci"]) for p in pr[4]])
    return P


def arrange3(q, top, bsc, tsc, rule):
    orders = {"n": list(top), "b": B.by_score(q, top, bsc), "t": B.by_score(q, top, tsc)}
    gap = {"n": B.zgap([p["score"] for p in top]), "b": B.zgap(bsc), "t": B.zgap(tsc)}
    ms = sorted("nbt", key=lambda m: -gap[m])  # 점수 차 큰 순(동점이면 nano, base, 셋째 순)
    win = ms[0]
    if rule == "b":
        t1 = {m: orders[m][0]["ci"] for m in "nbt"}
        grp = [m for m in "nbt" if any(o != m and abs(t1[m] - t1[o]) <= 1 for o in "nbt")]
        if len(grp) >= 2:
            votes = {m: sum(t1[o] == t1[m] for o in grp) for m in grp}
            win = max(grp, key=lambda m: (votes[m], gap[m]))
    out = [orders[win][0]]
    for m in ms:
        if all(orders[m][0] is not x for x in out):
            out.append(orders[m][0])
    return out + [p for p in orders[win] if all(p is not x for x in out)]


def five(q, rows, order):
    e1 = min(rows, key=lambda p: p["emb"])
    return select5(q, order, "emb1", emb_top={"text": e1["text"], "page": e1["page"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bge"])
    ap.add_argument("--rule", choices=["a", "b"])
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    P = prep("synth")
    n = len(P)
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    m3 = lambda r: (sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n)  # noqa: E731
    base = {key: rank(it, five(q, rows, B.arrange_c(q, top, bsc))) for key, q, it, rows, top, bsc in P}
    al_n = {key: rank(it, five(q, rows, top)) for key, q, it, rows, top, bsc in P}
    al_b = {key: rank(it, five(q, rows, B.by_score(q, top, bsc))) for key, q, it, rows, top, bsc in P}
    print(f"synth {n}문항, 기준 run99 설정(배치 c): Hit@1 {m3(base)[0]:.3f} / Hit@5 {m3(base)[1]:.3f} / MRR@5 {m3(base)[2]:.4f} | 단독 Hit@1: nano(전체 청크) {m3(al_n)[0]:.3f}, base(상위 20 재순위) {m3(al_b)[0]:.3f}", flush=True)
    result = {}
    for model in a.models:
        s = scores_for(model, "synth", [(key, q, p["ci"]) for key, q, _, _, top, _ in P for p in top])
        alone, dn, db, d_all = {}, 0, 0, 0
        rules = {"a": {}, "b": {}}
        for key, q, it, rows, top, bsc in P:
            tsc = [s[f"{key}|{p['ci']}"] for p in top]
            t_order = B.by_score(q, top, tsc)
            alone[key] = rank(it, five(q, rows, t_order))
            b1 = B.by_score(q, top, bsc)[0]
            dn += t_order[0] is not top[0]
            db += t_order[0] is not b1
            d_all += t_order[0] is not top[0] and t_order[0] is not b1
            for r in "ab":
                rules[r][key] = rank(it, five(q, rows, arrange3(q, top, bsc, tsc, r)))
        line = f"[{model}] 단독 Hit@1 {m3(alone)[0]:.3f} / Hit@5 {m3(alone)[1]:.3f} / MRR@5 {m3(alone)[2]:.4f} | 1위가 nano와 다른 문항 {dn}, base와 다른 문항 {db}, 둘 다와 다른 문항 {d_all}"
        result[model] = {"alone": m3(alone), "diff_nano": dn, "diff_base": db}
        for r, nm in (("a", "(가) 점수 차 최대"), ("b", "(나) 2표 구역 우선")):
            new = rules[r]
            fix = sum(new[k] == 1 and base[k] != 1 for k in base)
            brk = sum(base[k] == 1 and new[k] != 1 for k in base)
            ok = fix >= 2 * brk and fix - brk >= 3
            line += f"\n    {nm}: 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {m3(new)[0]:.3f} / Hit@5 {m3(new)[1]:.3f} / MRR@5 {m3(new)[2]:.4f} | {'기준 충족' if ok else '기각'}"
            result[model][r] = {"fix": fix, "brk": brk, "m": m3(new), "pass": ok}
        if m3(alone)[0] < 0.80:
            line += "\n    → 단독 Hit@1이 0.80 미만이라 제외 대상"
        print(line, flush=True)
    rf = B.V2 / "tri_result.json"
    prev = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
    prev.update(result)
    rf.write_text(json.dumps(prev, ensure_ascii=False), encoding="utf-8")
    if a.run and a.rule:
        from eval.v3_len import fill_max
        from eval.v3_r75 import src_of
        model = a.models[0]
        C = prep("contest")
        s = scores_for(model, "contest", [(key, q, p["ci"]) for key, q, _, _, top, _ in C for p in top])
        out = []
        for key, q, _, rows, top, bsc in C:
            t5 = five(q, rows, arrange3(q, top, bsc, [s[f"{key}|{p['ci']}"] for p in top], a.rule))
            ctx = [fill_max({"ci": ci}) if (ci := src_of(t)) is not None else t["text"][:500] for t in t5]
            out.append({"id": key, "question": q, "contexts": ctx})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        r99 = json.loads((CONTEST / "runs/run99/submission_run99.json").read_text(encoding="utf-8"))["results"]
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run99 대비 1위가 달라진 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r99))}/250,"
              f" 5칸이 하나라도 달라진 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r99))}/250")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run99", "변경": f"배치 c에 세 번째 모델 {NAMES[model]} 추가, 규칙 ({'가' if a.rule == 'a' else '나'})",
                                                   "명령": "python -m eval.v3_tri " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
