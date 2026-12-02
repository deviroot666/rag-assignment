"""run60 P1: 일반 텍스트 본문으로 제출 파일을 만들고 참고 지표를 낸다(CPU, API 없음). eval/plain_map.json(plain_build.py 결과)을 쓴다.
- 순위는 run53과 같음(run39 후보 + 중복 교체 70%). 본문만 '청크에 대응하는 일반 텍스트 구간을 가운데 둔 500자'로 바꾼다. 대응 위치를 못 찾은 청크는 기존 본문(확장 정리 + 앞뒤 균등).
- 자체 셋 점수는 참고용(자체 셋 정답은 markdown 청크에서 나왔음). 원문 문장 덮기 실험(1·2·3문장)도 같이 낸다.
사용: python -m eval.plain_exp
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
from eval.fill import _load, clean_ext, fill  # noqa: E402
from eval.judge import coverage, normalize  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402
from eval.select5 import select5  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
PM = json.loads((HERE / "plain_map.json").read_text(encoding="utf-8"))
chunks, pos = _load()


def plain_of(p):
    """원문 청크 passage → (제출 본문, 중복 판정용 자기 내용)."""
    e = PM[str(pos[(p["text"][:500], p["page"])])]
    if e["found"]:
        return {**p, "text": e["text"][:500]}, e["span"]
    return fill("", p, "both", None, "ext"), clean_ext(p["text"]).strip()


def select5_plain(cands, dedup=0.7):
    kept, dropped = [], []
    for p in cands:
        f, own = plain_of(p)
        if kept and any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept):
            dropped.append(f)
            continue
        kept.append(f)
        if len(kept) == 5:
            break
    return kept + dropped[:5 - len(kept)]


def main():
    ranges = load_clause_ranges()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in files.items()}
    print("자체 셋 참고 점수 (run53 순위, MRR@5/Hit@5/Hit@1) — 자체 셋 정답은 markdown 청크에서 나와 일반 텍스트 본문에 불리할 수 있음")
    ranks = {}
    for label in ("run53 본문(markdown 정리)", "run60 본문(일반 텍스트)"):
        line, tot = [label], [0.0, 0]
        for name, items in sets.items():
            ret = []
            for it, rows in zip(items, data[name]):
                od = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
                top = select5(it["question"], od, "base") if label.startswith("run53") else select5_plain(od)
                ret.append(top)
                ranks[(label, name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
            if name in DEV:
                tot[0] += m["MRR@5"] * len(items)
                tot[1] += len(items)
        c = Counter("6+" if ranks[(label, "synth", it["qid"])] is None else ranks[(label, "synth", it["qid"])] for it in sets["synth"])
        print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {[c[2], c[3], c[4], c[5], c['6+']]}")
    a_, b_ = "run53 본문(markdown 정리)", "run60 본문(일반 텍스트)"
    dev = [(n, it["qid"]) for n in DEV for it in sets[n]]
    lost = [x for x in dev if ranks[(a_, *x)] is not None and ranks[(b_, *x)] is None]
    worse = [x for x in dev if ranks[(a_, *x)] is not None and (ranks[(b_, *x)] is None or ranks[(b_, *x)] > ranks[(a_, *x)])]
    better = [x for x in dev if ranks[(b_, *x)] is not None and (ranks[(a_, *x)] is None or ranks[(b_, *x)] < ranks[(a_, *x)])]
    print(f"   run53 대비 run60(개발셋): 정답→오답 {len(lost)} {[x[1] for x in lost]}, 순위 하락 {len(worse)}, 순위 상승 {len(better)}")

    # 원문 문장 덮기 실험: 일반 텍스트 문서에서 문장 구간을 뽑는다
    pd = json.loads((HERE / "plain_doc.json").read_text(encoding="utf-8"))
    doc, starts = pd["doc"], pd["starts"]
    S = []
    for pno in range(len(starts) - 1):
        for s in re.split(r"(?<=[다요]\.)\s+", doc[starts[pno]:starts[pno + 1]].strip()):
            if len(normalize(s)) >= 15:
                S.append((pno + 1, s[:400]))
    by_page = defaultdict(list)
    for i, c in enumerate(chunks):
        by_page[int(c["page"])].append(i)

    def bgc(t):
        t = normalize(t)
        return Counter(t[i:i + 2] for i in range(len(t) - 1))
    raw = [{"text": c["text"][:500], "page": c["page"]} for c in chunks]
    BG = {"markdown 정리 + 앞뒤 균등(run53)": [bgc(fill("", p, "both", None, "ext")["text"]) for p in raw],
          "일반 텍스트 본문(run60)": [bgc(plain_of(p)[0]["text"]) for p in raw]}
    print("\n원문 문장 덮기 실험 (1,000구간씩)")
    for span in (1, 2, 3):
        random.seed(42 + span)
        idx = random.sample(range(len(S) - span), 1000)
        res = Counter()
        for i in idx:
            pg = S[i][0]
            g = bgc(" ".join(s for _, s in S[i:i + span]))
            t = sum(g.values())
            cand = [j for q in (pg - 1, pg, pg + 1) for j in by_page.get(q, [])]
            for m, bl in BG.items():
                res[m] += any(sum(min(c, bl[j][b]) for b, c in g.items()) / t >= 0.7 - 1e-12 for j in cand)
        print(f"  {span}문장: " + " | ".join(f"{m} {res[m] / 1000:.3f}" for m in BG))

    # 대회 제출 파일
    cands = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
    out, lens, fb = [], [], 0
    for r in cands:
        top = select5_plain(r["cands"])
        out.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in top]})
        lens += [len(p["text"][:500]) for p in top]
    used = [PM[str(pos[(p["text"][:500], p["page"])])]["found"] for r in cands for p in r["cands"][:5]]
    d = CONTEST / "runs" / "run60"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "submission.json"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"\nrun60 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | passage 평균 {statistics.mean(lens):.0f}자 | 상위 5개 원문 청크 중 일반 텍스트 대응 찾음 {sum(used)}/1250")

    print("\n표가 있는 쪽 비교")
    for pg in (19, 44, 79):
        ci = next(i for i in by_page[pg] if "|" in chunks[i]["text"] and PM[str(i)]["found"])
        p = raw[ci]
        print(f"\n[{pg}쪽, 청크 {chunks[ci]['id']}, 대응 포함률 {PM[str(ci)]['cov']}]")
        print("  markdown 원문 :", repr(p["text"][:260]))
        print("  markdown 정리 :", repr(fill("", p, "both", None, "ext")["text"][:260]))
        print("  일반 텍스트   :", repr(plain_of(p)[0]["text"][:260]))


if __name__ == "__main__":
    main()
