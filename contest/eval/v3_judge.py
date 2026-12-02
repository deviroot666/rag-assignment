"""1단계(1·2위 심판)와 2단계(구역 합산)를 run73 위에 옵션으로 얹는다. 제출 파일은 코드가 자동 생성하고 재현 가능하다(seed 42, 저장된 점수). API 없음.
기준 = run73: nano 상위 20개 + KURE-base 재순위 → 배치 c → 중복 교체 70% → 5위 임베딩 1위 → 확장 정리 → 앞뒤 균등.
 base 점수는 run73을 만들 때의 값(runs/run58/*_at_run73.json)을 쓴다. 옵션이 없으면 run73 제출 파일과 완전히 같아야 한다.

 --judge g1   nano 1위와 base 1위가 다른 문항만: 심판(Qwen3-Reranker-0.6B)이 run73의 1위·2위 청크 중 점수가 높은 쪽을 1위로. 바뀌면 1·2위만 맞바꾼다.
 --judge g2   g1에 더해, 둘이 같지만 배치 c에서 채택된 쪽의 표준화한 1·2위 점수 차이가 작은 문항(synth 하위 20% 문턱값을 한 번 정해 그대로 적용)에서도 1위·2위 중 심판이 고른다.
 --zone a|b   nano의 1위를 구역 점수로 정한 뒤(구역 = 그 청크 + 채움에 들어오는 앞뒤 이웃 청크) 배치 c를 그대로 적용. a: 구역 최고점 + 0.5 × 둘째, b: 상위 2개 합.
심판이 바꾸지 않은 문항은 run73과 완전히 같다(본문, 2~5위 포함).
사용: python -m eval.v3_judge --table            # synth 고침/깸 표
      python -m eval.v3_judge --judge g1 --run run90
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
from eval.build_v2 import CHUNKS, K, META, POS, V2, Aux, arrange_c, by_score, load_questions, zgap, zone_first  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402

G2_FILE = V2 / "g2_threshold.json"


def aux73(split):
    """run73을 만들 때의 base 점수로 되돌린 저장소."""
    aux = Aux(split)
    f = CONTEST / "runs" / "run58" / ("base_scores_self_at_run73.json" if split == "synth" else "scores_contest_at_run73.json")
    snap = json.loads(f.read_text(encoding="utf-8"))
    if split == "synth":
        items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
        for k, v in snap.items():
            name, qi, ci = k.split("|")
            if name == "synth":
                aux.store["base"][f"{items[int(qi)]['qid']}|{ci}"] = v
    else:
        aux.store["base"].update(snap)
    return aux


def nano_neighbors(split, need):
    """구역 합산용: 후보 목록에 없는 이웃 청크의 nano 점수(run54와 같은 입력: 위계 접두어 + 원문 청크)를 계산해 runs/v2/nano_<split>.json에 저장."""
    f = V2 / f"nano_{split}.json"
    s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [(k, q, ci) for k, q, ci in dict.fromkeys(need) if f"{k}|{ci}" not in s]
    if todo:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        print(f"[nano] 이웃 청크 점수 {len(todo)}쌍 계산 ({split})", flush=True)
        ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
        sc = ce.predict([(q, _prefix(META[ci], "path") + CHUNKS[ci]["text"][:500]) for _, q, ci in todo], batch_size=16, show_progress_bar=False)
        for (k, _, ci), x in zip(todo, sc):
            s[f"{k}|{ci}"] = float(x)
        f.write_text(json.dumps(s), encoding="utf-8")
        del ce
        torch.cuda.empty_cache()
    return s


def build(split, judge=None, zone=None, thr=None, aux=None):
    """[(키, 질문, 문항, passage 5개, 정보)]"""
    aux = aux or aux73(split)
    qs = load_questions(split, "run54")
    prep = []
    for key, q, it, rows in qs:
        top = by_score(q, rows, [p["score"] for p in rows], k=K)
        prep.append([key, q, it, rows, top])
    if zone:
        need = [(key, q, c) for key, q, _, rows, top in prep for p in top for c in (p["ci"] - 1, p["ci"] + 1)
                if 0 <= c < len(CHUNKS) and c not in {r["ci"] for r in rows}]
        extra = nano_neighbors(split, need)
        for pr in prep:
            key, q, _, rows, top = pr
            score_of = {p["ci"]: p["score"] for p in rows}
            for p in top:
                for c in (p["ci"] - 1, p["ci"] + 1):
                    if c not in score_of and f"{key}|{c}" in extra:
                        score_of[c] = extra[f"{key}|{c}"]
            pr[4] = zone_first(q, top, score_of, zone)
    out, qjobs = [], []
    for key, q, it, rows, top in prep:
        bsc = [aux.get("base", key, p["ci"]) for p in top]
        b_order = by_score(q, top, bsc)
        order = arrange_c(q, top, bsc)
        e1 = min(rows, key=lambda p: p["emb"])
        t5 = select5(q, order, "emb1", emb_top={"text": e1["text"], "page": e1["page"]})
        differ = top[0] is not b_order[0]
        lead_nano = zgap([p["score"] for p in top]) >= zgap(bsc)
        gap = zgap([p["score"] for p in top]) if lead_nano else zgap(bsc)
        # 최종 1·2위 passage의 원문 청크(순서 목록 앞에서부터 본문이 같은 것)
        src = []
        for t in t5[:2]:
            src.append(next((p for p in order if p["page"] == t["page"] and POS.get((p["text"][:500], p["page"])) is not None
                             and _same(p, t)), None))
        info = dict(differ=differ, gap=gap, src=src, swapped=False)
        out.append([key, q, it, t5, info])
        if judge and src[0] is not None and src[1] is not None:
            qjobs += [(key, q, src[0]["ci"]), (key, q, src[1]["ci"])]
    if judge:
        aux.ensure("qwen", qjobs)
        for rec in out:
            key, q, it, t5, info = rec
            a, b = info["src"]
            if a is None or b is None:
                continue
            cond = info["differ"] or (judge == "g2" and thr is not None and info["gap"] < thr)
            if cond and aux.get("qwen", key, b["ci"]) > aux.get("qwen", key, a["ci"]):
                rec[3] = [t5[1], t5[0]] + t5[2:]
                info["swapped"] = True
            info["judged"] = cond
    return out


_fill_cache = {}


def _same(p, t):
    """제출 passage t가 원문 청크 p에서 나온 것인가."""
    from eval.fill import fill
    k = (p["ci"])
    if k not in _fill_cache:
        _fill_cache[k] = fill("", p, "both", None, "ext")["text"]
    return _fill_cache[k] == t["text"]


def ranks_of(res, ranges):
    return {key: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None) for key, _, it, t5, _ in res}


def summary(name, r, base):
    n = len(r)
    fix = sum(r[k] == 1 and base[k] != 1 for k in r)
    brk = sum(base[k] == 1 and r[k] != 1 for k in r)
    h1, h5, mrr = sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n
    b1, b5, bm = sum(v == 1 for v in base.values()) / n, sum(v is not None for v in base.values()) / n, sum(1 / v if v else 0 for v in base.values()) / n
    adopt = "채택 기준 충족" if fix >= 2 * brk and fix > 0 else "기각"
    print(f"{name}: 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {h1:.3f} ({h1 - b1:+.3f}) / Hit@5 {h5:.3f} ({h5 - b5:+.3f}) / MRR@5 {mrr:.4f} ({mrr - bm:+.4f}) | {adopt}", flush=True)
    return fix, brk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--judge", choices=["g1", "g2"])
    ap.add_argument("--zone", choices=["a", "b"])
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    aux = aux73("synth")
    base_res = build("synth", aux=aux)
    base = ranks_of(base_res, ranges)
    gaps = sorted(info["gap"] for *_, info in base_res)
    thr = gaps[int(len(gaps) * 0.2)]
    G2_FILE.write_text(json.dumps({"threshold": thr, "정의": "synth 242문항에서 배치 c가 채택한 모델의 표준화한 1·2위 점수 차이의 하위 20% 경계"}, ensure_ascii=False), encoding="utf-8")
    if a.table:
        n = len(base)
        print(f"synth {n}문항, 기준 run73: Hit@1 {sum(v == 1 for v in base.values()) / n:.3f} / Hit@5 {sum(v is not None for v in base.values()) / n:.3f} / MRR@5 {sum(1 / v if v else 0 for v in base.values()) / n:.4f}")
        print(f"G2 문턱값(synth 하위 20%): 표준화 점수 차이 {thr:.3f} 미만")
        for name, kw in (("1단계 G1 (다른 문항만 심판)", dict(judge="g1")), ("1단계 G2 (G1 + 점수 차 작은 문항)", dict(judge="g2", thr=thr)),
                         ("2단계 구역 (가) 최고점+0.5×둘째", dict(zone="a")), ("2단계 구역 (나) 상위 2개 합", dict(zone="b"))):
            res = build("synth", aux=aux, **kw)
            summary(name, ranks_of(res, ranges), base)
            if kw.get("judge"):
                jd = sum(info.get("judged", False) for *_, info in res)
                sw = sum(info["swapped"] for *_, info in res)
                print(f"   심판 대상 {jd}문항, 1·2위를 맞바꾼 문항 {sw}")
        return
    kw = dict(judge=a.judge, zone=a.zone, thr=thr if a.judge == "g2" else None)
    res = build("synth", aux=aux, **kw)
    summary("synth", ranks_of(res, ranges), base)
    if a.run:
        t0 = time.time()
        cres = build("contest", **kw)
        out = [{"id": key, "question": q, "contexts": [p["text"][:500] for p in t5]} for key, q, _, t5, _ in cres]
        r73 = json.loads((CONTEST / "runs/run73/submission_run73.json").read_text(encoding="utf-8"))["results"]
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        d1 = sum(x["contexts"][0] != y["contexts"][0] for x, y in zip(out, r73))
        d5 = sum(x["contexts"] != y["contexts"] for x, y in zip(out, r73))
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {time.time() - t0:.0f}초) | run73 대비 1위가 달라진 문항 {d1}/250, 5칸이 하나라도 달라진 문항 {d5}/250"
              + (" (run73과 완전히 같음)" if d5 == 0 else ""))
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run73", "옵션": {"judge": a.judge, "zone": a.zone, "g2_threshold": thr if a.judge == "g2" else None},
                                                   "명령": "python -m eval.v3_judge " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
