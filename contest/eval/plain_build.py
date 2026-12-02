"""run60 P1: 일반 텍스트 본문 만들기(CPU, API 없음). pymupdf가 있는 .venv로 실행한다.
1) policy.pdf를 pymupdf get_text로 쪽별 추출 → 머리글·바닥글·쪽 번호 제거(window_chunker.page_lines) → 쪽을 이어 한 줄 문서로(쪽 경계 문단 잇기, 연속 공백 한 칸)
2) 기존 청크마다 일반 텍스트의 대응 구간을 찾는다: 청크 쪽 번호의 앞뒤 1쪽 범위에서, 청크 본문(확장 정리)의 글자 2-gram을 가장 많이 담는 같은 길이 구간.
   포함률이 MIN_COV 미만이면 '못 찾음'으로 두고 기존 본문을 쓴다.
3) 찾은 구간을 가운데 두고 일반 텍스트에서 앞뒤 균등으로 500자를 채운 본문을 eval/plain_map.json에 저장(policy.pdf 파생물, git 제외).
실행: .venv/Scripts/python.exe -m eval.plain_build
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import _load, clean_ext  # noqa: E402

MIN_COV = 0.6
WIN = 500


def norm_map(text):
    """판정기와 같은 정규화(NFKC, 공백·문장부호·제어문자 제거)를 하면서, 정규화된 글자 → 원문 위치 대응을 만든다."""
    out, idx = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if unicodedata.category(c)[0] not in ("Z", "P", "C"):
                out.append(c)
                idx.append(i)
    return "".join(out), idx


def bg(t):
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def main():
    import pymupdf
    from eval.window_chunker import page_lines
    pages = page_lines(pymupdf.open(str(CONTEST / "policy.pdf")))
    doc, starts = "", []
    for ls in pages:
        t = re.sub(r"\s+", " ", " ".join(ls)).strip()
        starts.append(len(doc))
        doc += t + " "
    starts.append(len(doc))
    N, idx = norm_map(doc)
    # 원문 위치 → 정규화 위치(쪽 범위를 정규화 좌표로 바꾸려고)
    import bisect
    def npos(o):  # noqa: E306
        return bisect.bisect_left(idx, o)
    chunks, _ = _load()
    res, found = {}, 0
    for ci, c in enumerate(chunks):
        cn, _ = norm_map(clean_ext(c["text"]))
        L = len(cn)
        p = int(c["page"])
        r0, r1 = npos(starts[max(0, p - 2)]), npos(starts[min(len(pages), p + 1)])
        best, bs = -1.0, r0
        if L >= 4:
            g = bg(cn)
            tot = sum(g.values())
            for s in list(range(r0, max(r0 + 1, r1 - L + 1), 8)):
                w = bg(N[s:s + L])
                cov = sum(min(v, w[k]) for k, v in g.items()) / tot
                if cov > best:
                    best, bs = cov, s
            for s in range(max(r0, bs - 8), min(max(r0, r1 - L), bs + 8) + 1):
                w = bg(N[s:s + L])
                cov = sum(min(v, w[k]) for k, v in g.items()) / tot
                if cov > best:
                    best, bs = cov, s
        ok = best >= MIN_COV
        entry = {"found": ok, "cov": round(best, 3), "page": p}
        if ok:
            s, e = idx[bs], idx[min(bs + L, len(idx)) - 1] + 1
            mid = (s + e) // 2
            a = max(0, min(mid - WIN // 2, len(doc) - WIN))
            entry.update(span=doc[s:e].strip(), text=doc[a:a + WIN].strip(), s=s, e=e)
            found += 1
        res[str(ci)] = entry
    (HERE / "plain_map.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    (HERE / "plain_doc.json").write_text(json.dumps({"doc": doc, "starts": starts}, ensure_ascii=False), encoding="utf-8")
    n = len(chunks)
    covs = [v["cov"] for v in res.values()]
    print(f"일반 텍스트 {len(doc):,}자 ({len(pages)}쪽) | 청크 {n}개 중 대응 위치 찾음 {found} ({found / n:.1%}), 못 찾음 {n - found} ({(n - found) / n:.1%})")
    print("포함률 분포:", {k: sum(lo <= x < hi for x in covs) for k, (lo, hi) in {"<0.6": (-1, 0.6), "0.6~0.8": (0.6, 0.8), "0.8~0.95": (0.8, 0.95), "0.95+": (0.95, 2)}.items()})
    miss = [(ci, v) for ci, v in res.items() if not v["found"]]
    print("못 찾은 청크의 쪽:", sorted({v["page"] for _, v in miss})[:40], "| 평균 길이", round(sum(len(chunks[int(ci)]["text"]) for ci, _ in miss) / max(1, len(miss))))


if __name__ == "__main__":
    main()
