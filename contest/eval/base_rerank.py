"""run58·59: KURE-Reranker-base(Qwen3-1.7B 기반 cross-encoder)로 KURE-nano 상위 K개를 다시 순위 매긴다. API 호출 없음.
입력은 nano와 같은 형식(`[특약 > 관 > 조]` 위계 접두어 + 본문)이고 본문은 확장 기호 정리판(clean_ext)이다. fp16, 작은 배치.
 probe   : 자체 셋 50문항(세트별 앞 10문항) × 상위 10개로 메모리·속도 확인. 메모리가 모자라면 최대 길이를 줄여 다시 시도.
 self    : 자체 셋 전체 × nano 상위 K개(run35 캐시 순위) 점수를 runs/run58/base_scores_self.json에 저장(이어하기 가능)
 contest : 대회 질문 × nano 상위 K개(runs/<src>/scores_contest.json 순위) 점수를 runs/run58/scores_contest.json에 저장(대회 질문 포함, git 제외)
 compare : 자체 셋에서 nano / base / nano+base RRF 비교 (5개 고르기는 run54와 같은 select5: 중복 교체 70% + 확장 정리 + 앞뒤 균등)
 build   : run58(base 순위), run59(nano+base RRF) 제출 파일 생성 + 형식 검사
사용: python -m eval.base_rerank probe | self [--k 20] | contest --src run54 [--k 20] | compare | build --src run54
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

MODEL = "nlpai-lab/KURE-Reranker-base"
OUT = CONTEST / "runs" / "run58"
RRF_K = 60
DEV = ["바텀업", "탑다운", "탑다운2", "synth"]


def load_model(max_length):
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    return CrossEncoder(MODEL, device="cuda", max_length=max_length, model_kwargs={"torch_dtype": torch.float16})


def predict(ce, pairs, bs):
    return [float(x) for x in ce.predict(pairs, batch_size=bs, show_progress_bar=False)]


def chunks_meta():
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    return chunks, meta


def text_of(meta, ci, text):
    return _prefix(meta[ci], "path") + clean_ext(text).strip()


def self_top(k):
    """자체 셋 질문별 nano 상위 k개: [(세트, 문항, [row...])]"""
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    out = []
    for name, f in files.items():
        items = json.loads((HERE / f).read_text(encoding="utf-8"))
        for qi, (it, rows) in enumerate(zip(items, data[name])):
            ci = {(p["text"], p["page"]): p for p in rows}
            od = rerank_filtered(it["question"], rows, len(rows), k=k, detector=detect_fuzzy)
            out.append((name, qi, it, [ci[(p["text"], p["page"])] for p in od]))
    return out


def contest_top(src, k):
    chunks, _ = chunks_meta()
    sc = json.loads((CONTEST / "runs" / src / "scores_contest.json").read_text(encoding="utf-8"))
    out = []
    for r in sc:
        rows = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"], "ci": c["ci"], "emb": min(c["ranks"])} for c in r["cands"]]
        ci = {(p["text"], p["page"]): p for p in rows}
        od = rerank_filtered(r["question"], rows, len(rows), k=k, detector=detect_fuzzy)
        e1 = min(rows, key=lambda p: p["emb"])
        out.append((r, [ci[(p["text"], p["page"])] for p in od], e1))
    return out


def run_scoring(jobs, store, save, bs, max_length):
    """jobs: [(키, 질문, 본문)], store: {키: 점수}. 480쌍마다 저장."""
    todo = [j for j in jobs if j[0] not in store]
    print(f"계산할 쌍 {len(todo)}개 (이미 있음 {len(jobs) - len(todo)})", flush=True)
    if not todo:
        return
    ce = load_model(max_length)
    t0 = time.time()
    for b in range(0, len(todo), 240):
        part = todo[b:b + 240]
        for j, x in zip(part, predict(ce, [(j[1], j[2]) for j in part], bs)):
            store[j[0]] = x
        save()
        done = min(b + 240, len(todo))
        print(f"  {done}/{len(todo)} ({time.time() - t0:.0f}초, {done / (time.time() - t0):.1f}쌍/초)", flush=True)


def orders(q, top, base_scores):
    """nano 순서(top)와 base 점수로 세 가지 순위: nano / base / RRF. 모두 특약 이름 제한을 다시 건다."""
    n = len(top)
    rb = {j: r + 1 for r, j in enumerate(sorted(range(n), key=lambda j: -base_scores[j]))}
    res = {"nano": top}
    for name, sc in (("base", base_scores), ("rrf", [1 / (RRF_K + j + 1) + 1 / (RRF_K + rb[j]) for j in range(n)])):
        rows = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(top, sc)]
        res[name] = rerank_filtered(q, rows, n, k=n, detector=detect_fuzzy)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "self", "contest", "compare", "build", "fixlong"])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--src", default="run54")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512, dest="ml")
    ap.add_argument("--model", help="다른 재순위기로 같은 절차를 돌릴 때(예: Qwen/Qwen3-Reranker-0.6B)")
    ap.add_argument("--out", help="점수를 저장할 run 폴더(기본 run58)")
    ap.add_argument("--runs", nargs=2, default=["run58", "run59"], help="build: base 순위 run, nano+base RRF run")
    a = ap.parse_args()
    if a.model:
        globals()["MODEL"] = a.model
    if a.out:
        globals()["OUT"] = CONTEST / "runs" / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    chunks, meta = chunks_meta()
    self_f, con_f = OUT / "base_scores_self.json", OUT / "scores_contest.json"
    if a.mode == "probe":
        import torch
        tops = self_top(10)
        pick = []
        for name in SETS:
            pick += [t for t in tops if t[0] == name][:10]
        pairs = [(it["question"], text_of(meta, p["ci"], p["text"])) for _, _, it, top in pick for p in top]
        for ml in (a.ml, 384, 256):
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                ce = load_model(ml)
                t0 = time.time()
                sc = predict(ce, pairs, a.bs)
                dt = time.time() - t0
                print(f"성공: max_length {ml}, 배치 {a.bs}, {len(pairs)}쌍 {dt:.0f}초 ({len(pairs) / dt:.1f}쌍/초), GPU 최대 사용 {torch.cuda.max_memory_allocated() / 2**30:.2f}GB / 예약 {torch.cuda.max_memory_reserved() / 2**30:.2f}GB")
                (OUT / "probe.json").write_text(json.dumps({"max_length": ml, "bs": a.bs, "pairs_per_sec": len(pairs) / dt}), encoding="utf-8")
                # 50문항에서 1등이 nano와 같은 비율(참고)
                i, same = 0, 0
                for _, _, it, top in pick:
                    s = sc[i:i + len(top)]
                    i += len(top)
                    same += max(range(len(top)), key=lambda j: s[j]) == 0
                print(f"참고: 50문항 중 base 1등이 nano 1등과 같은 문항 {same}")
                return
            except torch.cuda.OutOfMemoryError:
                print(f"메모리 부족: max_length {ml}", flush=True)
                del ce
        print("실패: 최대 길이를 256까지 줄여도 메모리 부족")
        sys.exit(2)
    if a.mode == "fixlong":
        # 최대 길이 512를 넘어 끝(답변 틀)이 잘린 쌍만 max_length 600으로 다시 채점해 덮어쓴다(run69~: 최대 길이 560 이상 지시 반영)
        from transformers import AutoTokenizer
        from eval.c2_c3 import TEMPLATE
        tok = AutoTokenizer.from_pretrained(MODEL)
        targets = []
        if self_f.exists():
            st = json.loads(self_f.read_text(encoding="utf-8"))
            targets.append((self_f, st, [(f"{name}|{qi}|{p['ci']}", it["question"], text_of(meta, p["ci"], p["text"])) for name, qi, it, top in self_top(a.k) for p in top]))
        if con_f.exists():
            st = json.loads(con_f.read_text(encoding="utf-8"))
            targets.append((con_f, st, [(f"{r['id']}|{p['ci']}", r["question"], text_of(meta, p["ci"], p["text"])) for r, top, _ in contest_top(a.src, a.k) for p in top]))
        ce = None
        for path, st, jobs in targets:
            long = [j for j in jobs if j[0] in st and len(tok(TEMPLATE.format(q=j[1], d=j[2]), add_special_tokens=False)["input_ids"]) > 512]
            print(f"{path.name}: 512토큰 초과 쌍 {len(long)}/{len(jobs)}", flush=True)
            if not long:
                continue
            ce = ce or load_model(600)
            new = predict(ce, [(j[1], j[2]) for j in long], 2)
            chg = sum(abs(st[j[0]] - x) > 0.5 for j, x in zip(long, new))
            for j, x in zip(long, new):
                st[j[0]] = x
            path.write_text(json.dumps(st), encoding="utf-8")
            print(f"  다시 채점 {len(long)}쌍, 점수가 0.5 이상 바뀐 쌍 {chg}", flush=True)
        return
    if a.mode == "self":
        store = json.loads(self_f.read_text(encoding="utf-8")) if self_f.exists() else {}
        jobs = [(f"{name}|{qi}|{p['ci']}", it["question"], text_of(meta, p["ci"], p["text"])) for name, qi, it, top in self_top(a.k) for p in top]
        run_scoring(jobs, store, lambda: self_f.write_text(json.dumps(store), encoding="utf-8"), a.bs, a.ml)
        return
    if a.mode == "contest":
        store = json.loads(con_f.read_text(encoding="utf-8")) if con_f.exists() else {}
        jobs = [(f"{r['id']}|{p['ci']}", r["question"], text_of(meta, p["ci"], p["text"])) for r, top, _ in contest_top(a.src, a.k) for p in top]
        run_scoring(jobs, store, lambda: con_f.write_text(json.dumps(store), encoding="utf-8"), a.bs, a.ml)
        return
    from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok
    from eval.make_run01 import check_format
    from eval.select5 import select5
    if a.mode == "compare":
        store = json.loads(self_f.read_text(encoding="utf-8"))
        ranges = load_clause_ranges()
        rets, ranks, miss = {}, {}, 0
        by_set = {}
        for name, qi, it, top in self_top(a.k):
            sc = [store.get(f"{name}|{qi}|{p['ci']}") for p in top]
            if any(x is None for x in sc):
                miss += 1
                top = [p for p, x in zip(top, sc) if x is not None]
                sc = [x for x in sc if x is not None]
            by_set.setdefault(name, []).append(it)
            for k, od in orders(it["question"], top, sc).items():
                t5 = select5(it["question"], od, "base")
                rets.setdefault((k, name), []).append(t5)
                ranks[(k, name, it["qid"])] = next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)
        print(f"자체 셋 nano 상위 {a.k}개 재순위 비교 (점수 없는 문항 {miss}) | MRR@5/Hit@5/Hit@1, synth는 기호 제거 정답")
        summary = {}
        for k, label in (("nano", "nano (run54 방식)"), ("base", "base"), ("rrf", "nano+base RRF")):
            line, tot = [label], [0.0, 0]
            for name, items in by_set.items():
                m, _ = evaluate(items, normalize_retrieved(rets[(k, name)], {}), ranges)
                line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
                if name in DEV:
                    tot[0] += m["MRR@5"] * len(items)
                    tot[1] += len(items)
            c = Counter("6+" if ranks[(k, "synth", it["qid"])] is None else ranks[(k, "synth", it["qid"])] for it in by_set["synth"])
            extra = ""
            if k != "nano":
                dev = [(n, it["qid"]) for n in DEV for it in by_set[n]]
                b = lambda x: ranks[("nano", *x)]  # noqa: E731
                r = lambda x: ranks[(k, *x)]  # noqa: E731
                extra = (f" | nano 대비(개발셋) 정답→오답 {sum(b(x) is not None and r(x) is None for x in dev)}, 순위 하락 {sum(b(x) is not None and (r(x) is None or r(x) > b(x)) for x in dev)},"
                         f" 순위 상승 {sum(r(x) is not None and (b(x) is None or r(x) < b(x)) for x in dev)}")
            print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra, flush=True)
            summary[k] = tot[0] / tot[1]
        (OUT / "compare.json").write_text(json.dumps(summary), encoding="utf-8")
        return
    if a.mode == "build":
        store = json.loads(con_f.read_text(encoding="utf-8"))
        outs = {"nano": [], "base": [], "rrf": []}
        moved = Counter()
        for r, top, _ in contest_top(a.src, a.k):
            sc = [store[f"{r['id']}|{p['ci']}"] for p in top]
            od = orders(r["question"], top, sc)
            for k in outs:
                t5 = select5(r["question"], od[k], "base")
                outs[k].append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in t5]})
            moved["base"] += od["base"][0]["text"] != top[0]["text"]
            moved["rrf"] += od["rrf"][0]["text"] != top[0]["text"]
        for k, run in (("base", a.runs[0]), ("rrf", a.runs[1])):
            d = CONTEST / "runs" / run
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"submission_{run}.json"
            path.write_text(json.dumps({"results": outs[k]}, ensure_ascii=False, indent=2), encoding="utf-8")
            errs, size = check_format(path)
            diff = sum(x != y for r1, r2 in zip(outs["nano"], outs[k]) for x, y in zip(r1["contexts"], r2["contexts"]))
            print(f"{run} ({k}) 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 1등 청크가 nano와 다른 문항 {moved[k]}/250 | run54와 다른 passage {diff}/1250")


if __name__ == "__main__":
    main()
