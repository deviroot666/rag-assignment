"""겹침 창(window) 청킹: policy.pdf 원문(pymupdf 텍스트)에서 쪽 머리말·꼬리말을 지우고 문장 단위로 이어 붙여
최대 MAXLEN자 창을 만들되, 다음 창은 앞 창의 절반쯤에서 시작한다(문장 경계 기준). 쪽 경계도 넘는다.
목적: 정답 근거가 청크 경계에 걸려 70% 포함 판정을 놓치는 경우를 줄인다(기존 Recursive 500/100의 상한 약 0.965).
청크 쪽 번호는 창의 첫 문장 쪽. 특약 쪽 범위 판정은 이 쪽 번호로 한다.
사용: python eval/window_chunker.py [--maxlen 450] → eval/chunks_window.json (git 제외)
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

STRIDE = 0.5  # 다음 창 시작 위치(앞 창 길이 대비 비율)
HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "policy.pdf"
SPLIT = re.compile(r"(?<=[다요]\.)\s+|(?<=\.)\s+(?=(?:[①-⑳]|\d+\.|[가-하]\.)\s)|\s+(?=[①-⑳])|\s+(?=제\d+조\s)")


def page_lines(doc):
    pages = [[l.strip() for l in pg.get_text().replace("\x01", " ").split("\n") if l.strip()] for pg in doc]
    # 머리말·꼬리말만 지운다: 쪽 맨 위 2줄과 맨 아래 4줄 중 문서 번호, 쪽 번호, 회사명, 여러 쪽 같은 자리에 반복되는 짧은 줄.
    # (본문의 반복 줄, 예: 표 칸·조 제목은 지우지 않는다)
    edge = Counter(l for ls in pages for l in set(ls[:2] + ls[-4:]))
    out = []
    for ls in pages:
        n = len(ls)
        keep = [l for k, l in enumerate(ls)
                if not ((k < 2 or k >= n - 4) and (re.fullmatch(r"\d{1,3}|\d{15,}|SHINHAN LIFE", l) or (edge[l] >= 3 and len(l) <= 40)))]
        out.append(keep)
    return out


def sentences(pages):
    sents = []
    for pno, ls in enumerate(pages, 1):
        text = re.sub(r"\s+", " ", " ".join(ls)).strip()
        for s in SPLIT.split(text):
            s = s.strip()
            if not s:
                continue
            while len(s) > 400:  # 아주 긴 문장(표 등)은 잘라서 넣는다
                sents.append((pno, s[:300]))
                s = s[300:]
            sents.append((pno, s))
    return sents


def windows(sents, maxlen):
    rows, i = [], 0
    while i < len(sents):
        j, n = i, 0
        while j < len(sents) and n + len(sents[j][1]) + 1 <= maxlen:
            n += len(sents[j][1]) + 1
            j += 1
        if j == i:
            j = i + 1
        text = " ".join(s for _, s in sents[i:j])[:500]
        rows.append({"id": f"w{len(rows):05d}", "page": sents[i][0], "text": text})
        if j >= len(sents):
            break
        # 다음 창 시작: 창 길이의 절반을 넘는 첫 문장
        half, k = n * STRIDE, i
        acc = 0
        while k < j and acc < half:
            acc += len(sents[k][1]) + 1
            k += 1
        i = max(k, i + 1)
    return rows


def main():
    import pymupdf
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxlen", type=int, default=450)
    a = ap.parse_args()
    with pymupdf.open(PDF) as doc:
        pages = page_lines(doc)
    rows = windows(sentences(pages), a.maxlen)
    (HERE / "chunks_window.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    L = [len(r["text"]) for r in rows]
    print(f"창 청크 {len(rows)}개, 평균 {sum(L) / len(L):.0f}자, 최대 {max(L)}자, 150자 미만 {sum(x < 150 for x in L)}개")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
