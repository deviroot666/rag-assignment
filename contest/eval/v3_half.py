"""가설 C: 두 모델의 1위가 갈린 문항의 1위 칸에 두 후보를 반씩(가공 250자 + 250자) 담기. 기준 = run123, 본문 = run106 방식(공백·ASCII 문장부호 제거).
창: 청크(정리한 500자)에서 가공 글자 기준 250자 창을 50자 간격으로 만든다. 채점 입력은 위계 접두어 + 그 창의 읽을 수 있는 원문(공백 유지), 제출 본문은 가공 글자열.
  python -m eval.v3_half stage1                 # synth: 정답 청크의 최고점 창이 정답을 0.7 이상 담는 비율(v1, v2)
  python -m eval.v3_half stage2 [--run run125]  # 적용과 synth 평가(1단계 기준을 넘었을 때만)
창 점수는 runs/v2/half_<모델>_<split>.json에 저장. seed 42, API 없음."""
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
import eval.build_v2 as B
from eval.fill import clean_ext, clean_text
from eval.judge import coverage
from eval.path_index import _prefix
from eval.v3_r75 import t_np

MODELS = {"nano": ("nlpai-lab/KURE-Reranker-nano", False, 16), "base": ("nlpai-lab/KURE-Reranker-base", True, 4)}
W, STEP = 250, 50
_win = {}


def windows(ci):
    """[(읽을 수 있는 원문 창, 가공 글자열 창)] — 가공 기준 250자, 50자 간격(끝 창 포함)."""
    if ci not in _win:
        R = clean_text(clean_ext(B.CHUNKS[ci]["text"][:500])).strip()
        pos = [i for i, ch in enumerate(R) if t_np(ch)]  # 가공 후 남는 글자의 원문 위치
        n = len(pos)
        starts = list(range(0, max(1, n - W + 1), STEP))
        if n > W and starts[-1] != n - W:
            starts.append(n - W)
        out = []
        for s in starts:
            e = min(s + W, n)
            raw = R[pos[s]:pos[e - 1] + 1] if n else R
            out.append((raw, t_np(raw)))
        _win[ci] = out
    return _win[ci]


def score(split, jobs):
    """jobs [(키, 질문, ci)] → {모델: {"키|ci": [창 점수...]}}"""
    res = {}
    for m, (name, half, bs) in MODELS.items():
        f = B.V2 / f"half_{m}_{split}.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs) if f"{k}|{ci}" not in s]
        if todo:
            import gc
            import torch
            from sentence_transformers import CrossEncoder
            torch.manual_seed(42)
            ce = CrossEncoder(name, device="cuda", max_length=512, **({"model_kwargs": {"torch_dtype": torch.float16}} if half else {}))
            pairs, idx = [], []
            for k, q, ci in todo:
                ws = windows(ci)
                idx.append((f"{k}|{ci}", len(ws)))
                pairs += [(q, _prefix(B.META[ci], "path") + raw) for raw, _ in ws]
            t0 = time.time()
            sc = [float(x) for x in ce.predict(pairs, batch_size=bs, show_progress_bar=False)]
            print(f"[{m}] {split}: 창 {len(pairs)}개 채점 (청크 {len(todo)}개, {time.time() - t0:.0f}초)", flush=True)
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


def best(S, key, ci, how):
    """how: nano | base | avg(두 점수를 창들 사이에서 표준화해 평균) → 창 번호"""
    import statistics
    ws = windows(ci)
    if len(ws) == 1:
        return 0
    def z(m):
        v = S[m][f"{key}|{ci}"]
        mu, sd = statistics.mean(v), (statistics.pstdev(v) or 1.0)
        return [(x - mu) / sd for x in v]
    v = z("nano") if how == "nano" else z("base") if how == "base" else [a + b for a, b in zip(z("nano"), z("base"))]
    return max(range(len(ws)), key=lambda i: v[i])


def stage1():
    items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
    wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))
    cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
    S = score("synth", [(it["qid"], it["question"], cid[it["source_chunk"]]) for it in items])
    n = len(items)
    print(f"synth {n}문항, 정답 출처 청크의 가공 250자 창(50자 간격). 청크당 창 평균 {sum(len(windows(cid[it['source_chunk']])) for it in items) / n:.1f}개")
    for v in ("v1", "v2"):
        row = {}
        for how in ("nano", "base", "avg"):
            row[how] = sum(coverage(wide[it["qid"]][v], windows(cid[it["source_chunk"]])[best(S, it["qid"], cid[it["source_chunk"]], how)][1]) >= 0.7 - 1e-12 for it in items)
        mid = sum(coverage(wide[it["qid"]][v], windows(cid[it["source_chunk"]])[len(windows(cid[it["source_chunk"]])) // 2][1]) >= 0.7 - 1e-12 for it in items)
        any_ = sum(any(coverage(wide[it["qid"]][v], w[1]) >= 0.7 - 1e-12 for w in windows(cid[it["source_chunk"]])) for it in items)
        whole = sum(coverage(wide[it["qid"]][v], t_np(clean_text(clean_ext(B.CHUNKS[cid[it["source_chunk"]]]["text"][:500])))) >= 0.7 - 1e-12 for it in items)
        print(f"  정답 {v}: 최고점 창이 정답을 0.7 이상 담는 비율 — nano {row['nano'] / n:.3f} ({row['nano']}), base {row['base'] / n:.3f} ({row['base']}), 표준화 평균 {row['avg'] / n:.3f} ({row['avg']})"
              f" | 가운데 창 {mid / n:.3f} ({mid}) | 상한(어느 창이든 담음) {any_ / n:.3f} ({any_}) | 청크 전체(채움 없음)가 담는 비율 {whole / n:.3f} ({whole})")
        (B.V2 / f"half_stage1_{v}.json").write_text(json.dumps({**row, "mid": mid, "any": any_, "whole": whole, "n": n}), encoding="utf-8")


LOW = [11, 16, 25, 27, 29, 78, 81, 113, 149, 181, 194, 195, 196, 216, 217, 218, 231]  # run113·run123의 docling 안전망 대상 쪽


def stage2(run):
    from eval import v3_pathfix as PF
    PF.BODY["mode"] = "np"
    from eval.clause_filter import detect_fuzzy
    from eval.evaluate import load_clause_ranges, passage_ok
    from eval.v3_wide import collect
    ranges = load_clause_ranges()
    wide = json.loads((HERE / "synth_gold_wide.json").read_text(encoding="utf-8"))

    def has_net(r):  # run123에서 안전망 passage가 2위 칸에 들어간 문항(그 문항은 건드리지 않는다)
        if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in LOW:
            return True
        return bool(detect_fuzzy(r["q"])) and max(r["rows"], key=lambda p: p["score"])["ci"] not in r["src"]

    def target(r):
        a, b = r["src"][0], r["src"][1]
        return (r["n1"] != r["b1"] and a is not None and b is not None and {a, b} == {r["n1"], r["b1"]} and abs(a - b) > 1 and not has_net(r))

    out = {}
    for split in ("synth", "contest"):
        R = collect(split)
        T = [r for r in R if target(r)]
        S = score(split, [(r["key"], r["q"], c) for r in T for c in r["src"][:2]])
        gaps = sorted(r["gap"] for r in T)
        med = gaps[len(gaps) // 2] if gaps else 0
        for r in R:
            r["half"] = None
            if target(r):
                a, b = r["src"][0], r["src"][1]
                ia, ib = best(S, r["key"], a, "avg"), best(S, r["key"], b, "avg")
                wa, wb = windows(a)[ia][1], windows(b)[ib][1]
                first = {"text": (wa + wb)[:500], "page": r["b5"][0]["page"]}
                # 반대쪽 창: 최고점 창이 덮지 못한 끝을 포함하도록 청크의 반대쪽 끝에 붙인 250자(창이 하나뿐이면 같은 창)
                opp = lambda c, i: windows(c)[0 if i >= len(windows(c)) / 2 else -1][1]  # noqa: E731
                second = {"text": (opp(a, ia) + opp(b, ib))[:500], "page": r["b5"][0]["page"]}
                r["lay125"] = [first, r["b5"][0], r["b5"][1], r["b5"][2], r["b5"][3]]
                r["lay129"] = [first, second, r["b5"][2], r["b5"][3], r["b5"][4]]
                r["half"] = r["lay129"] if LAYOUT == "run129" else r["lay125"]
                r["small"] = r["gap"] <= med
        out[split] = R
        print(f"[{split}] 두 모델 1위가 갈린 문항 {sum(r['n1'] != r['b1'] for r in R)}, 그중 반씩 담는 대상 {len(T)} (겹치거나 붙은 후보·안전망 문항·2위가 중복 교체된 문항 제외), 점수 차가 작은 절반 {sum(r.get('small', False) for r in T)}", flush=True)
    R = out["synth"]
    n = len(R)
    ok_all = True
    summary = {}
    for v in ("v1", "v2"):
        rank = lambda r, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok({**r["it"], "gold_text": wide[r["key"]][v]}, p, ranges)), None)  # noqa: E731
        old = {r["key"]: rank(r, r["b5"]) for r in R}
        m = lambda d: (sum(x == 1 for x in d.values()) / n, sum(x is not None for x in d.values()) / n, sum(1 / x if x else 0 for x in d.values()) / n)  # noqa: E731
        print(f"  synth 정답 {v}, 기준(run123 방식): Hit@1 {m(old)[0]:.3f} / Hit@5 {m(old)[1]:.3f} / MRR@5 {m(old)[2]:.4f}")
        for lay in ("lay125", "lay129"):
            new = {r["key"]: rank(r, r[lay]) if r["half"] is not None else old[r["key"]] for r in R}
            fix = sum(new[k] == 1 and old[k] != 1 for k in old)
            brk = sum(old[k] == 1 and new[k] != 1 for k in old)
            up = sum((new[k] or 9) < (old[k] or 9) for k in old)
            down = sum((new[k] or 9) > (old[k] or 9) for k in old)
            outn = sum(old[k] is not None and new[k] is None for k in old)
            summary[(v, lay)] = (m(new)[2], down, outn, fix, brk)
            print(f"    {'run125 배치(2위에 기존 passage 받침)' if lay == 'lay125' else 'run129 배치(2위도 반씩, 3~5위 그대로)'}: Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} ({m(new)[2] - m(old)[2]:+.4f})"
                  f" | 1위 고침 {fix} / 깸 {brk} | 순위 오름 {up} / 내림 {down} / 5위 밖으로 {outn} | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음"), flush=True)
    if LAYOUT == "run129":
        ok_all = all(summary[(v, "lay129")][2] == 0 and summary[(v, "lay129")][1] <= 1 and summary[(v, "lay129")][0] > summary[(v, "lay125")][0] for v in ("v1", "v2"))
        print("  run129 채택 기준(5위 밖으로 0, 순위 내림 ≤ 1, MRR@5가 run125 배치보다 높음 — v1·v2 모두): " + ("충족" if ok_all else "미달"))
    else:
        ok_all = all(summary[(v, "lay125")][3] - summary[(v, "lay125")][4] >= 2 and summary[(v, "lay125")][3] >= 2 * summary[(v, "lay125")][4] for v in ("v1", "v2"))
    C = out["contest"]
    print(f"대회 250문항: 1위 칸이 바뀌는 문항 {sum(r['half'] is not None for r in C)}")
    if run and ok_all:
        from eval.make_run01 import check_format
        r123 = json.loads((CONTEST / "runs/run123/submission_run123.json").read_text(encoding="utf-8"))["results"]
        res = []
        for r, ref in zip(C, r123):
            assert r["key"] == ref["id"]
            if r["half"] is not None:
                assert ref["contexts"] == [b["text"] for b in r["b5"]], "대상 문항의 run123 구성이 예상과 다르다"
            res.append({"id": ref["id"], "question": ref["question"], "contexts": [b["text"][:500] for b in r["half"]] if r["half"] is not None else list(ref["contexts"])})
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": res}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(res)}문항, 칸 수 {set(len(x['contexts']) for x in res)}, 최대 길이 {max(len(c) for x in res for c in x['contexts'])}) | run123과 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(res, r123))}")
        (d / "config.json").write_text(json.dumps({"run": run, "기준": "run123", "배치": LAYOUT, "변경": "두 모델 1위가 갈린 문항의 1위 칸 = 두 후보의 최고점 250자 창을 이어 붙임" + (", 2위 칸 = 두 후보의 반대쪽 250자 창을 이어 붙임, 3~5위는 run123 그대로" if LAYOUT == "run129" else ", 2위 = 배치 c 1위의 기존 500자") + " (떨어진 두 구간을 이어 붙인 passage — 강사 고지 대상)", "명령": "python -m eval.v3_half stage2 --layout " + LAYOUT + " --run " + run, "seed": 42, "API": "사용 안 함"},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
    elif run:
        print("채택 기준 미달 → 파일을 만들지 않는다.")


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["stage1", "stage2"])
ap.add_argument("--run")
ap.add_argument("--layout", choices=["run125", "run129"], default="run129")
a = ap.parse_args()
LAYOUT = a.layout
if a.cmd == "stage1":
    stage1()
else:
    stage2(a.run)
