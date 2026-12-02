"""3단계(교체판): run73에서 정답이 5위 밖인 문항을 5칸 안에 넣기. 1~3위는 바꾸지 않는다. 저장된 점수 + 로컬 모델만, API 없음, 재현 가능(seed 42).
 A. base 1위가 run73의 1위나 2위에 들어가 있는지
 B. synth에서 정답이 5위 밖인 문항의 문항별 표와 원인 분류
 C. 신호별 구조율: 신호의 'run73 5칸에 없는 최상위 후보'를 4위 칸 또는 5위 칸에 넣을 때 고친 수(5위 밖 → 안)·깬 수(5위 안 → 밖)
    신호: nano 전체 청크 재순위 / KURE-base 순위(= run58 설정) / Qwen3(nano·base 상위 10 합집합) / BM25(글자 2-gram: 형태소 분석기 미설치) / 임베딩
 E. --signal S --slot 4|5 --run runNN : 대회 파일 생성(1~3위와 본문 구성은 run73과 같음)
사용: python -m eval.v3_slot            (A~C 보고)
      python -m eval.v3_slot --signal base --slot 5 --run run95
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import CHUNKS, K, META, _jsonl, arrange_c, bm25_orders, by_score, load_questions, union10  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext, fill  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402
from eval.v3_judge import aux73  # noqa: E402

SIGNALS = ["nano_full", "base", "qwen", "bm25", "emb"]
NAME = {"nano_full": "nano 전체 청크 재순위", "base": "KURE-base 순위(= run58 설정)", "qwen": "Qwen3(상위 10 합집합)", "bm25": "BM25(글자 2-gram)", "emb": "임베딩"}
_fc = {}


def filled(p):
    if p["ci"] not in _fc:
        _fc[p["ci"]] = fill("", p, "both", None, "ext")
    return _fc[p["ci"]]


def nano_full(split, keys_q):
    """필요한 문항만 전체 청크 nano 점수(run68과 같은 입력)를 계산·저장. synth: runs/synth_full, 대회: runs/run68."""
    f = CONTEST / "runs" / ("synth_full" if split == "synth" else "run68") / "full_scores.jsonl"
    done = _jsonl(f) if f.exists() else {}
    todo = [(k, q) for k, q in keys_q if k not in done]
    if todo:
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        print(f"[nano 전체 청크] {len(todo)}문항 × {len(CHUNKS)}쌍 계산", flush=True)
        ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
        docs = [_prefix(m, "path") + clean_ext(c["text"][:500]).strip() for c, m in zip(CHUNKS, META)]
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as w:
            for k, q in todo:
                sc = ce.predict([(q, d) for d in docs], batch_size=16, show_progress_bar=False)
                done[k] = [round(float(x), 4) for x in sc]
                w.write(json.dumps({"id": k, "scores": done[k]}) + "\n")
                w.flush()
    return done


def prepare(split):
    aux = aux73(split)
    R = []
    for key, q, it, rows in load_questions(split, "run54"):
        top = by_score(q, rows, [p["score"] for p in rows], k=K)
        bsc = [aux.get("base", key, p["ci"]) for p in top]
        b_order = by_score(q, top, bsc)
        order = arrange_c(q, top, bsc)
        emb_sorted = sorted(rows, key=lambda p: p["emb"])
        t5 = select5(q, order, "emb1", emb_top={"text": emb_sorted[0]["text"], "page": emb_sorted[0]["page"]})
        src = [next((p for p in order + emb_sorted[:1] if filled(p)["text"] == t["text"]), None) for t in t5]
        R.append(dict(key=key, q=q, it=it, rows=rows, top=top, bsc=bsc, b_order=b_order, order=order, emb_sorted=emb_sorted, t5=t5, src=src))
    return R, aux


def signal_lists(split, R, aux, which, keys=None):
    """문항별 신호 순위표 {신호: [후보...]}. keys가 있으면 그 문항만 nano 전체 점수를 계산한다."""
    if "qwen" in which:
        jobs = []
        for r in R:
            u, _ = union10(r["q"], r["top"], r["bsc"])
            jobs += [(r["key"], r["q"], p["ci"]) for p in u]
        aux.ensure("qwen", jobs)
    full = nano_full(split, [(r["key"], r["q"]) for r in R if keys is None or r["key"] in keys]) if "nano_full" in which else {}
    bm = bm25_orders([r["q"] for r in R]) if "bm25" in which else None
    allrows = [{"text": c["text"][:500], "page": c["page"], "ci": i} for i, c in enumerate(CHUNKS)]
    for n, r in enumerate(R):
        s = {}
        if "base" in which:
            s["base"] = r["b_order"]
        if "emb" in which:
            s["emb"] = r["emb_sorted"]
        if "qwen" in which:
            u, _ = union10(r["q"], r["top"], r["bsc"])
            s["qwen"] = by_score(r["q"], u, [aux.get("qwen", r["key"], p["ci"]) for p in u])
        if "bm25" in which:
            s["bm25"] = by_score(r["q"], allrows, [float(x) for x in bm[n]], k=30)
        if "nano_full" in which and r["key"] in full:
            s["nano_full"] = by_score(r["q"], allrows, full[r["key"]], k=30)
        r["sig"] = s


def pick(r, sig, slot):
    """신호의 최상위 후보 중 run73 5칸(바꿀 칸 제외)에 없는 것. 없으면 None."""
    keep = [t for i, t in enumerate(r["t5"]) if i != slot - 1]
    have = {p["ci"] for p in r["src"] if p is not None}
    for p in r["sig"].get(sig, []):
        if p["ci"] in have:
            continue
        own = clean_ext(p["text"]).strip()
        if any(coverage(own, k["text"]) >= 0.7 - 1e-12 for k in keep):
            continue
        return p
    return None


def replaced(r, sig, slot):
    p = pick(r, sig, slot)
    if p is None:
        return r["t5"], None
    t5 = list(r["t5"])
    t5[slot - 1] = filled(p)
    return t5, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", choices=SIGNALS)
    ap.add_argument("--slot", type=int, choices=[4, 5])
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    R, aux = prepare("synth")
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    for r in R:
        r["rank"] = rank(r["it"], r["t5"])
    if a.signal:
        signal_lists("synth", R, aux, [a.signal])
        fix = brk = 0
        for r in R:
            if a.signal not in r["sig"]:
                continue
            nr = rank(r["it"], replaced(r, a.signal, a.slot)[0])
            fix += r["rank"] is None and nr is not None
            brk += r["rank"] is not None and nr is None
        print(f"synth: {NAME[a.signal]}의 최상위 후보를 {a.slot}위 칸에 → 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}")
        if a.run:
            C, caux = prepare("contest")
            signal_lists("contest", C, caux, [a.signal])
            out, ch = [], 0
            for r in C:
                t5, p = replaced(r, a.signal, a.slot)
                ch += p is not None
                out.append({"id": r["key"], "question": r["q"], "contexts": [x["text"][:500] for x in t5]})
            r73 = json.loads((CONTEST / "runs/run73/submission_run73.json").read_text(encoding="utf-8"))["results"]
            d = CONTEST / "runs" / a.run
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"submission_{a.run}.json"
            path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
            errs, size = check_format(path)
            same123 = all(x["contexts"][:3] == y["contexts"][:3] for x, y in zip(out, r73))
            other = 4 if a.slot == 5 else 5
            same_other = all(x["contexts"][other - 1] == y["contexts"][other - 1] for x, y in zip(out, r73))
            print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | {a.slot}위 칸이 바뀐 문항 {ch}/250 | run73 대비 1위가 달라진 문항 "
                  f"{sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r73))} | 1~3위 동일 {same123}, {other}위 동일 {same_other}")
            (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run73", "옵션": {"signal": a.signal, "slot": a.slot},
                                                       "명령": "python -m eval.v3_slot " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    # A
    for split, RR in (("synth", R), ("대회", prepare("contest")[0])):
        pos = {1: 0, 2: 0, "다른 칸": 0, "5칸에 없음(중복 교체 등)": 0}
        for r in RR:
            b1 = r["b_order"][0]
            i = next((k for k, p in enumerate(r["src"]) if p is b1), None)
            pos[1 if i == 0 else 2 if i == 1 else "다른 칸" if i is not None else "5칸에 없음(중복 교체 등)"] += 1
        print(f"A. {split} {len(RR)}문항에서 base 1위의 위치: 1위 {pos[1]}, 2위 {pos[2]}, 3~5위 {pos['다른 칸']}, 5칸에 없음 {pos['5칸에 없음(중복 교체 등)']}")
    # B
    out5 = [r for r in R if r["rank"] is None]
    edge = {r["key"] for r in R if r["rank"] in (4, 5, None)}
    signal_lists("synth", R, aux, SIGNALS, keys=edge)
    print(f"\nB. synth에서 정답이 5위 밖인 문항 {len(out5)}개")
    cause = {}
    for r in out5:
        it = r["it"]
        gold = [i for i, c in enumerate(CHUNKS) if passage_ok(it, filled({"text": c["text"][:500], "page": c["page"], "ci": i}), ranges)]
        emb = {p["ci"]: p["emb"] for p in r["rows"]}

        def rk(lst):
            return next((k + 1 for k, p in enumerate(lst) if p["ci"] in gold), None)
        cov = max(coverage(it["gold_text"], t["text"]) for t in r["t5"])
        in_order = rk(r["order"])
        # 중복 교체로 빠졌는가: 순서상 5번째로 채택된 후보보다 앞에 있었는데 5칸에 없는 경우
        last = max((r["order"].index(p) for p in r["src"] if p is not None and p in r["order"]), default=-1)
        dedup = in_order is not None and in_order - 1 < last
        why = "후보 밖(임베딩 100위 밖)" if not any(g in emb for g in gold) else "중복 교체로 탈락" if dedup else "본문에 일부만 포함" if cov >= 0.5 else "재순위 6위 이하"
        cause[why] = cause.get(why, 0) + 1
        print(f" {r['key']} [{it.get('type')}/{it.get('kind')}] 정답 청크 수 {len(gold)} | 임베딩 순위 {min((emb[g] for g in gold if g in emb), default='100위 밖')} | nano(후보 100) 순위 {rk(by_score(r['q'], r['rows'], [p['score'] for p in r['rows']]))}"
              f" | nano 전체 재순위 {rk(r['sig'].get('nano_full', []))} | base {rk(r['sig']['base']) or '20위 밖'} | Qwen3 {rk(r['sig']['qwen']) or '범위 밖'} | BM25(2-gram) {rk(r['sig']['bm25']) or '30위 밖'}"
              f" | run73 순서에서 {in_order}번째 | 중복 교체로 탈락 {dedup} | 5칸 본문의 정답 포함률 최대 {cov:.2f} → {why}")
    print(" 원인 분류:", cause)
    # C
    print("\nC. 신호별 구조율 (synth, 고침 = 5위 밖 → 안, 깸 = 5위 안 → 밖)")
    n4, n5 = sum(r["rank"] == 4 for r in R), sum(r["rank"] == 5 for r in R)
    print(f"   참고: run73에서 정답이 4위인 문항 {n4}, 5위인 문항 {n5}, 5위 밖 {len(out5)}")
    for sig in SIGNALS:
        line = [NAME[sig]]
        for slot in (4, 5):
            fix = brk = 0
            for r in R:
                if sig not in r["sig"]:
                    continue  # nano 전체 점수는 정답이 4·5위·밖인 문항만 계산(그 밖의 문항은 고침·깸이 생길 수 없음)
                nr = rank(r["it"], replaced(r, sig, slot)[0])
                fix += r["rank"] is None and nr is not None
                brk += r["rank"] is not None and nr is None
            line.append(f"{slot}위 칸: 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}")
        print("  " + " | ".join(line))


if __name__ == "__main__":
    main()
