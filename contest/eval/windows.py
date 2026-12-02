"""run50·51 E: 상위 청크 주변 창. 청크를 원문 순서대로 이어 붙인 문서(겹침은 한 번만)에서, 청크마다 기호 정리된 연속 500자 창 3개를 만든다.
 - center: 청크 가운데를 창 가운데에 둠 / before: 250자 앞으로 / after: 250자 뒤로
 - 창은 그 청크가 속한 구획(보통약관·각 특약·별첨, clause_map.json) 밖으로 나가지 않는다.
모델·API 없음(창 만들기만). 쪽(page)은 원래 청크 값을 유지한다.
"""
import json
from pathlib import Path

from eval.clause_acc import load_sections
from eval.fill import _load, _overlap, clean_text

HERE = Path(__file__).resolve().parent
WIN = 500
_st = {}


def _doc():
    if not _st:
        chunks, _ = _load()
        doc, spans = "", []
        for i, c in enumerate(chunks):
            t = c["text"]
            k = _overlap(chunks[i - 1]["text"], t) if i else 0
            if i and not k:
                doc += "\n"
            start = len(doc) - k
            doc += t[k:]
            spans.append((start, start + len(t)))
        secs = load_sections()
        bound = []
        for c, (s, e) in zip(chunks, spans):
            name = next((n for n, _, lo, hi in secs if lo <= int(c["page"]) <= hi), None)
            bound.append(name)
        sec_span = {}
        for name, (s, e) in zip(bound, spans):
            lo, hi = sec_span.get(name, (s, e))
            sec_span[name] = (min(lo, s), max(hi, e))
        _st.update(doc=doc, spans=spans, bound=bound, sec_span=sec_span)
    return _st


def window_at(center, lo, hi):
    """원문 위치 center를 가운데 두고, [lo, hi) 안에서 기호 정리된 500자 창을 만든다."""
    d = _doc()["doc"]
    center = max(lo, min(center, hi))
    left = clean_text(d[max(lo, center - 900):center])
    right = clean_text(d[center:min(hi, center + 900)])
    half = WIN // 2
    L, R = left[-half:], right[:half]
    if len(L) < half:
        R = right[:WIN - len(L)]
    if len(R) < half:
        L = left[-(WIN - len(R)):]
    return (L + R).strip()[:WIN]


def windows_of(ci):
    """청크 ci의 창 3개: [(이름, 본문)] (center, before, after)."""
    st = _doc()
    s, e = st["spans"][ci]
    lo, hi = st["sec_span"][st["bound"][ci]]
    mid = (s + e) // 2
    return [("center", window_at(mid, lo, hi)), ("before", window_at(mid - 250, lo, hi)), ("after", window_at(mid + 250, lo, hi))]


def adjacent(ci_a, ci_b):
    return abs(ci_a - ci_b) == 1
