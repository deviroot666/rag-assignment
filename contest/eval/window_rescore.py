"""run50·51 E: run45(run39 순위 + 기호 정리 + 앞뒤 균등 + 중복 교체 80%)의 상위 5개 청크마다 창 3개를 만들어 KURE로 다시 점수를 매긴다. API 호출 없음.
 full(run50): 창 15개를 점수순으로 정렬, 윗순위 창과 50% 이상 겹치는 창은 빼고 상위 5개(특약이 감지되면 그 범위 창 먼저). 모자라면 run45 passage로 채움.
 top1(run51): 1위 청크의 창 3개 중 점수가 가장 높은 것만 1위로 쓰고 2~5위는 run45 그대로.
자체 셋은 run35 캐시(같은 순위)로 채점하고, 대회 질문은 runs/run39/cands_contest.json으로 제출 파일을 만든다. synth는 기호 제거 정답.
사용: python -m eval.window_rescore
"""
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
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import _load, clean_text, fill  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402
from eval.windows import adjacent, windows_of  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
DEDUP = 0.8


def pick5(question, cands):
    """run45와 같은 선택: (제출 passage 5개, 그 원문 청크 5개)."""
    kept, orig, dropped = [], [], []
    for p in cands:
        f = fill(question, p, "both", None, True)
        own = clean_text(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= DEDUP - 1e-12 for k in kept):
            dropped.append((f, p))
            continue
        kept.append(f)
        orig.append(p)
        if len(kept) == 5:
            break
    for f, p in dropped[:5 - len(kept)]:
        kept.append(f)
        orig.append(p)
    return kept, orig


def main():
    chunks, pos = _load()
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
    contest = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
    # 질문 목록: (세트, 문항, 질문, 상위 10개 후보)
    Q = []
    for name, items in sets.items():
        for it, rows in zip(items, data[name]):
            Q.append((name, it, it["question"], rerank_filtered(it["question"], rows, len(rows), k=10, detector=detect_fuzzy)))
    for r in contest:
        Q.append(("대회", r, r["question"], r["cands"]))
    ci_of = lambda p: pos[(p["text"][:500], p["page"])]  # noqa: E731
    prep, pairs = [], {}
    adj = Counter()
    for name, it, q, cands in Q:
        base, orig = pick5(q, cands)
        grp = "대회" if name == "대회" else "자체"
        c3 = [ci_of(p) for p in cands[:3]]
        adj[grp + "_n"] += 1
        adj[grp + "_12"] += adjacent(c3[0], c3[1])
        adj[grp + "_12or13"] += adjacent(c3[0], c3[1]) or adjacent(c3[0], c3[2])
        o3 = [ci_of(p) for p in orig[:3]]
        adj[grp + "_final12or13"] += adjacent(o3[0], o3[1]) or adjacent(o3[0], o3[2])
        wins = []
        for rank, p in enumerate(orig):
            ci = ci_of(p)
            for wname, text in windows_of(ci):
                wins.append({"text": text, "page": p["page"], "ci": ci, "src": rank, "w": wname})
                pairs[(q, _prefix(meta[ci], "path") + text)] = None
        prep.append((name, it, q, base, wins))
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
    keys = list(pairs)
    t0 = time.time()
    for b in range(0, len(keys), 480):
        for k, x in zip(keys[b:b + 480], ce.predict(keys[b:b + 480], batch_size=16, show_progress_bar=False)):
            pairs[k] = float(x)
    print(f"창 {len(keys)}개 KURE 점수 계산 {time.time() - t0:.0f}초", flush=True)
    out = {"run45": {}, "full": {}, "top1": {}}
    stat = Counter()
    for name, it, q, base, wins in prep:
        for w in wins:
            w["score"] = pairs[(q, _prefix(meta[w["ci"]], "path") + w["text"])]
        order = sorted(wins, key=lambda w: -w["score"])
        secs = detect_fuzzy(q)
        if secs:
            inside = [w for w in order if any(s["start"] <= w["page"] <= s["end"] for s in secs)]
            order = inside + [w for w in order if w not in inside]
        sel = []
        for w in order:
            if any(coverage(w["text"], s["text"]) >= 0.5 for s in sel):
                continue
            sel.append(w)
            if len(sel) == 5:
                break
        full = [{"text": w["text"], "page": w["page"]} for w in sel]
        for p in base:  # 모자라면 run45 passage로 채움
            if len(full) == 5:
                break
            if not any(coverage(clean_text(p["text"]), s["text"]) >= 0.5 for s in full):
                full.append(p)
        for p in base:
            if len(full) == 5:
                break
            if p not in full:
                full.append(p)
        w1 = max((w for w in wins if w["src"] == 0), key=lambda w: w["score"])
        top1 = [{"text": w1["text"], "page": w1["page"]}] + base[1:]
        grp = "대회" if name == "대회" else "자체"
        stat[grp + "_full_top1_changed"] += full[0]["text"] != base[0]["text"]
        stat[grp + "_top1_changed"] += top1[0]["text"] != base[0]["text"]
        stat[grp + "_top1_win_" + w1["w"]] += 1
        stat[grp + "_full_first_src_" + str(sel[0]["src"])] += 1
        for k, v in (("run45", base), ("full", full), ("top1", top1)):
            out[k].setdefault(name, []).append(v)
    print("\n## E1 이웃 청크 집계 (KURE 순위 기준)")
    for g in ("대회", "자체"):
        n = adj[g + "_n"]
        print(f" {g} {n}문항: 1위·2위가 이웃 {adj[g + '_12']} ({adj[g + '_12'] / n:.0%}), 1위와 2위 또는 3위가 이웃 {adj[g + '_12or13']} ({adj[g + '_12or13'] / n:.0%})"
              f" | 중복 교체 후 최종 상위 3개에서 {adj[g + '_final12or13']} ({adj[g + '_final12or13'] / n:.0%})")
    print("\n## E6 자체 셋 점수 (MRR@5/Hit@5/Hit@1, synth는 기호 제거 정답)")
    ranks = {}
    for k, label in (("run45", "run45 (기준)"), ("full", "run50 전체 교체"), ("top1", "run51 1위만 교체")):
        line, tot = [label], [0.0, 0]
        for name, items in sets.items():
            m, _ = evaluate(items, normalize_retrieved(out[k][name], {}), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
            if name in DEV:
                tot[0] += m["MRR@5"] * len(items)
                tot[1] += len(items)
            for it, top in zip(items, out[k][name]):
                ranks[(k, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
        c = Counter("6+" if ranks[(k, "synth", it["qid"])] is None else ranks[(k, "synth", it["qid"])] for it in sets["synth"])
        extra = ""
        if k != "run45":
            dev = [(n, it["qid"]) for n in DEV for it in sets[n]]
            lost = sum(ranks[("run45", *x)] is not None and ranks[(k, *x)] is None for x in dev)
            worse = sum(ranks[("run45", *x)] is not None and (ranks[(k, *x)] is None or ranks[(k, *x)] > ranks[("run45", *x)]) for x in dev)
            better = sum(ranks[(k, *x)] is not None and (ranks[("run45", *x)] is None or ranks[(k, *x)] < ranks[("run45", *x)]) for x in dev)
            extra = f" | run45 대비(개발셋) 정답→오답 {lost}, 순위 하락 {worse}, 순위 상승 {better}"
        print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra)
    print("\n## 1위 passage 변화:", {k: v for k, v in sorted(stat.items())})
    tpl = contest
    for run, k in (("run50", "full"), ("run51", "top1")):
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        res = [{"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in top]} for r, top in zip(tpl, out[k]["대회"])]
        path = d / "submission.json"
        path.write_text(json.dumps({"results": res}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB)")


if __name__ == "__main__":
    main()
