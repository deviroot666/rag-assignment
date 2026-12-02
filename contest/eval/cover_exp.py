"""원문 문장 덮기 실험: policy.pdf 원문 텍스트(pymupdf)에서 뽑은 1·2·3문장 구간을 'passage 하나'가 70% 이상 덮는 비율을 채움 방식별로 잰다.
순위와 무관한 상한이다(그 구간을 덮는 passage가 772개 중 하나라도 있는가). 대회 정답이 기호 없는 원문 문장이라는 가정에서 본문 구성 실험의 기준으로 쓴다.
모든 방식에 기호 정리(clean)를 적용한다. API 호출·모델 없음.
실행: .venv/Scripts/python.exe -m eval.cover_exp [--n 1000]
"""
import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_acc import load_sections  # noqa: E402
from eval.fill import _load, fill  # noqa: E402
from eval.judge import normalize  # noqa: E402

MODES = [("원문 청크(정리 없음)", "none", False), ("정리만", "none", True), ("앞쪽만", "front", True), ("앞뒤 균등(현재)", "both", True),
         ("뒤쪽만", "back", True), ("앞30:뒤70", "ratio:0.3", True), ("앞70:뒤30", "ratio:0.7", True), ("문장 경계 맞춤", "sent", True)]
KIND = {"front": "앞부분", "main": "주계약", "special": "특약", "appendix": "별첨"}


def bg_of(text):
    t = normalize(text)
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def cov(g, pb):
    t = sum(g.values())
    return sum(min(c, pb[b]) for b, c in g.items()) / t if t else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    import pymupdf
    from eval.window_chunker import page_lines
    chunks, _ = _load()
    secs = load_sections()
    kind_of = lambda pg: next((KIND[k] for _, k, lo, hi in secs if lo <= pg <= hi), "?")  # noqa: E731
    pages = page_lines(pymupdf.open(str(CONTEST / "policy.pdf")))
    split = re.compile(r"(?<=[다요]\.)\s+")
    S = [(pno, s[:400]) for pno, ls in enumerate(pages, 1) for s in split.split(re.sub(r"\s+", " ", " ".join(ls)).strip()) if len(normalize(s)) >= 15]
    by_page = defaultdict(list)
    for i, c in enumerate(chunks):
        by_page[int(c["page"])].append(i)
    raw = [{"text": c["text"][:500], "page": c["page"]} for c in chunks]
    BG, LEN = {}, {}
    for label, mode, clean in MODES:
        ps = [fill("", p, mode, None, clean) for p in raw]
        BG[label] = [bg_of(p["text"][:500]) for p in ps]
        LEN[label] = sum(len(p["text"][:500]) for p in ps) / len(ps)
    print(f"원문 문장 {len(S)}개, 표본 {a.n}개씩 | passage 평균 길이: " + ", ".join(f"{k} {v:.0f}" for k, v in LEN.items()))
    total = {m: 0 for m in BG}
    for span in (1, 2, 3):
        random.seed(42 + span)
        idx = random.sample(range(len(S) - span), a.n)
        res = {m: Counter() for m in BG}
        cnt = Counter()
        for i in idx:
            pg = S[i][0]
            g = bg_of(" ".join(s for _, s in S[i:i + span]))
            cand = [j for q in (pg - 1, pg, pg + 1) for j in by_page.get(q, [])]
            k = kind_of(pg)
            cnt[k] += 1
            for m, bl in BG.items():
                ok = any(cov(g, bl[j]) >= 0.7 - 1e-12 for j in cand)
                res[m]["all"] += ok
                res[m][k] += ok
        print(f"\n{span}문장 구간 (n={a.n}; 구간별 n: " + ", ".join(f"{k} {cnt[k]}" for k in KIND.values()) + ")")
        for m in BG:
            total[m] += res[m]["all"]
            print(f"  {m:14} {res[m]['all'] / a.n:.3f} | " + " / ".join(f"{k} {res[m][k] / cnt[k]:.3f}" for k in KIND.values() if cnt[k]))
    print("\n1·2·3문장 평균: " + " | ".join(f"{m} {total[m] / (3 * a.n):.3f}" for m in BG))


if __name__ == "__main__":
    main()
