"""S3 참고 집계: run54(후보 300개)에서 run53(후보 100개) 대비 새로 상위 5개에 들어온 청크의 임베딩 순위와 구간. CPU, API 없음."""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_acc import load_sections
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.fill import _load, clean_ext, fill
from eval.judge import coverage

chunks, pos = _load()
meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
SECS = load_sections()


def kind(ci):
    pg = int(chunks[ci]["page"])
    k = next((k for _, k, lo, hi in SECS if lo <= pg <= hi), "?")
    m = meta[ci]
    path = " ".join(str(m.get(x) or "") for x in ("section", "gwan", "jo")) + " " + chunks[ci]["text"][:120]
    if k == "front":
        return "앞부분: 가이드북" if "가이드북" in path else "앞부분: 요약서" if "요약서" in path else "앞부분: 기타(안내·목차)"
    if k == "appendix":
        return "별첨: 분류표" if "분류표" in path else "별첨: 기타(법령 등)"
    return {"main": "주계약(보통약관)", "special": "특약"}.get(k, k)


def top5(q, cands):
    kept, orig = [], []
    for p in cands:
        f = fill("", p, "both", None, "ext")
        own = clean_ext(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= 0.7 - 1e-12 for k in kept):
            continue
        kept.append(f); orig.append(pos[(p["text"][:500], p["page"])])
        if len(kept) == 5:
            break
    return orig


c39 = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
s54 = json.loads((CONTEST / "runs/run54/scores_contest.json").read_text(encoding="utf-8"))
new, top1_new, qn, det_new = [], 0, 0, 0
for a, b in zip(c39, s54):
    q = a["question"]
    old = top5(q, a["cands"])
    rows = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"]} for c in b["cands"]]
    emb = {c["ci"]: min(c["ranks"]) for c in b["cands"]}
    od = rerank_filtered(q, rows, len(rows), k=20, detector=detect_fuzzy)
    cur = top5(q, od)
    added = [ci for ci in cur if ci not in old]
    qn += bool(added)
    det_new += bool(added) and bool(detect_fuzzy(q))
    top1_new += cur[0] != old[0]
    for ci in added:
        new.append((emb[ci], kind(ci), cur.index(ci) + 1))
print(f"run54에서 상위 5개에 새로 들어온 청크 {len(new)}개 ({qn}문항, 그중 특약 감지 문항 {det_new}) | 1위 청크가 바뀐 문항 {top1_new}")
r = [e for e, _, _ in new]
print("임베딩 순위 분포:", {k: sum(lo <= x <= hi for x in r) for k, (lo, hi) in {"1~100(순위 밀려 들어옴)": (1, 100), "101~150": (101, 150), "151~200": (151, 200), "201~300": (201, 300)}.items()})
print("구간:", dict(Counter(k for _, k, _ in new).most_common()))
print("들어온 자리(1~5위):", dict(sorted(Counter(p for _, _, p in new).items())))
print("101위 이후에서 온 청크의 구간:", dict(Counter(k for e, k, _ in new if e > 100).most_common()))
allk = Counter(kind(i) for i in range(len(chunks)))
print("참고: 전체 청크의 구간 비율", {k: f"{v / len(chunks):.0%}" for k, v in allk.most_common()})
