"""run66(채움 배분 조정)·run67(1위가 확실한 문항만 2위에 이어지는 구간) — 순위는 run53 그대로. 대회 1·2위 점수만 KURE-nano로 500쌍 계산, API 없음.
run66: 채움을 앞뒤 균등 대신 adapt(청크가 문단 중간에서 시작하면 앞 70, 문장 중간에서 끝나면 뒤 70, 둘 다거나 둘 다 아니면 균등).
run67: nano 1·2위 점수 차이가 GAP 이상인 문항만, 2위 자리에 1위 passage 바로 뒤 500자(확장 정리)를 넣고 기존 2~4위를 한 칸씩 민다.
지표 MRR@5/Hit@5/Hit@1, synth는 기호 제거 정답.
"""
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import _ends_clean, _load, _sides, _starts_clean, clean_ext, fill  # noqa: E402
from eval.judge import coverage, normalize  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402
from eval.windows import _doc  # noqa: E402

GAP = 4.0
DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
chunks, pos = _load()


def pick(cands, mode, dedup=0.7):
    kept, orig, dropped = [], [], []
    for p in cands:
        f = fill("", p, mode, None, "ext")
        own = clean_ext(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept):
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


def next_window(passage_text, p):
    """1위 passage 바로 뒤 500자(확장 정리): 원문 문서에서 1위 청크 끝 이후 글 중 passage가 뒤쪽 채움으로 이미 담은 부분은 건너뛴다. 구획 경계는 넘지 않는다."""
    st = _doc()
    ci = pos[(p["text"][:500], p["page"])]
    _, e = st["spans"][ci]
    _, hi = st["sec_span"][st["bound"][ci]]
    tail = clean_ext(st["doc"][e:min(hi, e + 1600)]).strip()
    used = 0
    for k in range(min(len(tail), 300), 5, -1):
        if passage_text.endswith(tail[:k].strip()):
            used = k
            break
    return tail[used:used + 500].strip()


def with_next(top, orig):
    nxt = next_window(top[0]["text"], orig[0])
    if len(nxt) < 80:
        return top, False
    return [top[0], {"text": nxt, "page": orig[0]["page"]}] + top[1:4], True


def main():
    ranges = load_clause_ranges()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
    ranks, n67 = {}, 0
    rets = defaultdict(list)
    for name, items in sets.items():
        for it, rows in zip(items, data[name]):
            sc = {(p["text"], p["page"]): p["score"] for p in rows}
            od = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
            gap = sc[(od[0]["text"], od[0]["page"])] - sc[(od[1]["text"], od[1]["page"])]
            b, ob = pick(od, "both")
            a, _ = pick(od, "adapt")
            c = b
            if gap >= GAP:
                c, did = with_next(b, ob)
                n67 += did
            for k, top in (("run53", b), ("run66", a), ("run67", c)):
                rets[(k, name)].append(top)
                ranks[(k, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
    for k, label in (("run53", "run53 (앞뒤 균등)"), ("run66", "run66 (배분 조정)"), ("run67", f"run67 (차이 {GAP} 이상 문항만 2위에 이어지는 구간)")):
        line, tot = [label], [0.0, 0]
        for name, items in sets.items():
            m, _ = evaluate(items, normalize_retrieved(rets[(k, name)], {}), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
            if name in DEV:
                tot[0] += m["MRR@5"] * len(items)
                tot[1] += len(items)
        c = Counter("6+" if ranks[(k, "synth", it["qid"])] is None else ranks[(k, "synth", it["qid"])] for it in sets["synth"])
        extra = ""
        if k != "run53":
            allq = [(n, it["qid"]) for n in sets for it in sets[n]]
            dev = [x for x in allq if x[0] in DEV]

            def b_(x):
                return ranks[("run53", *x)]

            def r_(x, k=k):
                return ranks[(k, *x)]
            extra = (f" | run53 대비(개발셋) 정답→오답 {sum(b_(x) is not None and r_(x) is None for x in dev)},"
                     f" 순위 하락 {sum(b_(x) is not None and (r_(x) is None or r_(x) > b_(x)) for x in dev)},"
                     f" 순위 상승 {sum(r_(x) is not None and (b_(x) is None or r_(x) < b_(x)) for x in dev)}"
                     f" | 홀드아웃 포함 전체 순위 하락 {sum(b_(x) is not None and (r_(x) is None or r_(x) > b_(x)) for x in allq)}")
        print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}" + extra, flush=True)
    print(f"자체 셋에서 run67 적용 문항(차이 {GAP} 이상) {n67}/427")

    raw = [{"text": c["text"][:500], "page": c["page"]} for c in chunks]
    kinds = Counter()
    for i in range(len(chunks)):
        pv, cu, _ = _sides(i)
        h, t = not _starts_clean(pv, cu), not _ends_clean(cu)
        kinds["앞 70" if h and not t else "뒤 70" if t and not h else "균등(둘 다 잘림)" if h and t else "균등(둘 다 온전)"] += 1
    print("청크 772개의 배분:", dict(kinds))
    pd = json.loads((HERE / "plain_doc.json").read_text(encoding="utf-8"))
    doc, starts = pd["doc"], pd["starts"]
    S = [(pno + 1, s[:400]) for pno in range(len(starts) - 1)
         for s in re.split(r"(?<=[다요]\.)\s+", doc[starts[pno]:starts[pno + 1]].strip()) if len(normalize(s)) >= 15]
    by_page = defaultdict(list)
    for i, c in enumerate(chunks):
        by_page[int(c["page"])].append(i)

    def bgc(t):
        t = normalize(t)
        return Counter(t[i:i + 2] for i in range(len(t) - 1))
    BG = {"앞뒤 균등(run53)": [bgc(fill("", p, "both", None, "ext")["text"]) for p in raw],
          "배분 조정(run66)": [bgc(fill("", p, "adapt", None, "ext")["text"]) for p in raw]}
    print("원문 문장 덮기 실험 (1,000구간씩. 문장 표본이 pymupdf 일반 텍스트라 참고용)")
    for span in (1, 2, 3):
        random.seed(42 + span)
        res = Counter()
        for i in random.sample(range(len(S) - span), 1000):
            pg = S[i][0]
            g = bgc(" ".join(s for _, s in S[i:i + span]))
            t = sum(g.values())
            cand = [j for q in (pg - 1, pg, pg + 1) for j in by_page.get(q, [])]
            for m, bl in BG.items():
                res[m] += any(sum(min(c, bl[j][b]) for b, c in g.items()) / t >= 0.7 - 1e-12 for j in cand)
        print(f"  {span}문장: " + " | ".join(f"{m} {res[m] / 1000:.3f}" for m in BG))

    cands = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
    pairs = [(r["question"], _prefix(meta[pos[(p["text"][:500], p["page"])]], "path") + p["text"][:500]) for r in cands for p in r["cands"][:2]]
    sc = [float(x) for x in ce.predict(pairs, batch_size=16, show_progress_bar=False)]
    out66, out67, base, n_apply, gaps = [], [], [], 0, []
    for qi, r in enumerate(cands):
        gap = sc[2 * qi] - sc[2 * qi + 1]
        gaps.append(gap)
        b, ob = pick(r["cands"], "both")
        a, _ = pick(r["cands"], "adapt")
        c = b
        if gap >= GAP:
            c, did = with_next(b, ob)
            n_apply += did
        base.append([p["text"][:500] for p in b])
        out66.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in a]})
        out67.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in c]})
    print(f"대회 250문항: 1·2위 점수 차이 {GAP} 이상 {sum(g >= GAP for g in gaps)}문항, 그중 run67 적용 {n_apply}문항 (차이 중앙값 {statistics.median(gaps):.2f})")
    for run, out in (("run66", out66), ("run67", out67)):
        d = CONTEST / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        path = d / "submission.json"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        L = [len(c) for r in out for c in r["contexts"]]
        print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 평균 {statistics.mean(L):.0f}자"
              f" | run53과 다른 passage {sum(x != y for r, b_ in zip(out, base) for x, y in zip(r['contexts'], b_))}/1250, 문항 {sum(r['contexts'] != b_ for r, b_ in zip(out, base))}/250")


if __name__ == "__main__":
    main()
