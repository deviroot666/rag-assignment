"""이웃 채움(run39): 선택된 청크가 500자보다 짧을 때 앞·뒤 이웃 청크 본문으로 500자까지 채운다. 순위는 건드리지 않고 제출 본문만 바꾼다.
청크는 policy.pdf를 순서대로 자른 것이라 청크 i의 앞뒤 글은 청크 i-1, i+1이다(겹침은 한 번만 넣는다). 쪽(page)은 원래 청크 값을 유지한다.
mode: none(원문) / back(뒤쪽만) / front(앞쪽만) / both(앞뒤 균등) / qwin(질문과 가장 비슷한 문장을 가운데 둔 500자 창)
qwin의 문장 유사도는 로컬 임베딩(bge-m3) 코사인이다. 질문만 보고 정답 정보는 쓰지 않는다.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_LEN = 500
_st = {}


def _load():
    if not _st:
        chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda c: c["id"])
        _st["chunks"] = chunks
        _st["pos"] = {(c["text"][:500], c["page"]): i for i, c in enumerate(chunks)}
    return _st["chunks"], _st["pos"]


def _overlap(a, b):
    """a의 꼬리와 b의 머리가 겹치는 최대 길이."""
    for n in range(min(len(a), len(b), 200), 4, -1):
        if a[-n:] == b[:n]:
            return n
    return 0


def _sides(i):
    """청크 i의 (앞에 붙일 글, 본문, 뒤에 붙일 글). 겹치는 부분은 뺀다."""
    chunks, _ = _load()
    cur = chunks[i]["text"][:MAX_LEN]
    prev = nxt = ""
    if i > 0:
        p = chunks[i - 1]["text"]
        k = _overlap(p, cur)
        prev = p[:len(p) - k] + ("" if k else "\n")
    if i + 1 < len(chunks):
        n = chunks[i + 1]["text"]
        k = _overlap(cur, n)
        nxt = ("" if k else "\n") + n[k:]
    return prev, cur, nxt


def split_sentences(text):
    """(시작 위치, 문장) 목록. 줄바꿈과 '다.' 같은 문장 끝에서 자른다."""
    out, pos = [], 0
    for m in re.finditer(r"[^\n]+", text):
        line, base = m.group(), m.start()
        last = 0
        for e in re.finditer(r"(?<=[.다요음함])[.]?\s+", line):
            if e.end() - last >= 15:
                out.append((base + last, line[last:e.end()]))
                last = e.end()
        if line[last:].strip():
            out.append((base + last, line[last:]))
    return [(s, t) for s, t in out if len(t.strip()) >= 5] or [(0, text)]


def best_sentence(question, text, embed):
    """text 안에서 질문과 가장 비슷한 문장의 (시작, 끝)."""
    sents = split_sentences(text)
    if len(sents) == 1:
        return sents[0][0], sents[0][0] + len(sents[0][1])
    qv = embed([question])[0]
    sv = embed([t for _, t in sents])
    j = max(range(len(sents)), key=lambda k: float(qv @ sv[k]))
    return sents[j][0], sents[j][0] + len(sents[j][1])


_BOUND = re.compile(r"(?<=[다요]\.)\s+|\s+(?=[①-⑳])|\s+(?=제\s?\d+조)")


def _to_boundary(text, back):
    """back=True: text 끝에서 거꾸로 가장 가까운 문장 경계까지의 글자 수(잘린 문장의 앞부분 길이).
    back=False: text 처음부터 첫 문장 경계까지의 글자 수(잘린 문장의 뒷부분 길이). 경계가 없으면 0."""
    ms = list(_BOUND.finditer(text))
    if not ms:
        return 0
    return len(text) - ms[-1].end() if back else ms[0].start()


def clean_text(t):
    """기호 정리(run41): <br>과 세로줄(|)을 공백으로 바꾸고 연속 공백·줄바꿈을 한 칸으로 줄인다. 글자 사이 공백은 지우지 않는다."""
    return re.sub(r"\s+", " ", t.replace("<br>", " ").replace("|", " "))


# 확장 기호 정리(run53) 항목별 정규식. 줄 단위 항목(머리글·바닥글)을 먼저 지우고 나머지 기호를 지운다.
EXT_PATTERNS = [
    ("이미지 자리 표시", re.compile(r"<!--.*?-->|\*\*==>.*?<==\*\*", re.S)),
    ("머리글(상품명 줄)", re.compile(r"(?m)^[ \t]*[^\n|#]{2,45}\(무배당, 갱신형\)[ \t]*\d{0,3}[ \t]*$")),
    ("바닥글(문서번호)", re.compile(r"\d{14,}")),
    ("바닥글(SHINHAN LIFE)", re.compile(r"SHINHAN LIFE[ \t]*\d{0,3}")),
    ("바닥글(쪽 번호 줄)", re.compile(r"(?m)^[ \t]*\d{1,3}[ \t]*$")),
    ("표 구분 줄(---)", re.compile(r"-{3,}")),
    ("목차 점선", re.compile(r"[.·…]{3,}")),
    ("HTML 태그(<br> 외)", re.compile(r"</?(?!br>)[a-zA-Z][a-zA-Z0-9]*>")),
    ("# 머리 기호", re.compile(r"#+")),
    ("** 굵게", re.compile(r"\*\*")),
    ("__ 밑줄", re.compile(r"__+")),
    ("백틱", re.compile(r"`+")),
    ("~~ 취소선", re.compile(r"~~")),
    ("이스케이프 문자", re.compile(r"[\\](?=[_*#\[\]()|<>~`\-])")),
]


def clean_ext(t):
    """확장 기호 정리: EXT_PATTERNS 항목을 모두 지운 뒤 기본 정리(<br>, 세로줄 → 공백, 연속 공백 한 칸). 문장 안의 하이픈·괄호·숫자는 그대로 둔다."""
    t = _drop_running_headers(t)
    for _, pat in EXT_PATTERNS:
        t = pat.sub(" ", t)
    return clean_text(t)


_FOOT = re.compile(r"\d{14,}|SHINHAN LIFE|^[ \t]*\d{1,3}[ \t]*$")


def _drop_running_headers(t):
    """쪽 머리글로 반복되는 상품명 줄(예: '…(무배당, 갱신형) 약관 가이드북')을 지운다. 바닥글(문서번호·SHINHAN LIFE·쪽 번호) 바로 앞뒤 줄에 붙은 짧은 줄만 대상이다.
    표 행·제목(#)·긴 문장 안의 상품명은 본문이므로 건드리지 않는다."""
    if "(무배당, 갱신형)" not in t:
        return t
    lines = t.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    drop = set()
    for k, i in enumerate(idx):
        ln = lines[i].strip()
        if "(무배당, 갱신형)" not in ln or len(ln) > 60 or ln.startswith(("|", "#")):
            continue
        prev = lines[idx[k - 1]] if k else ""
        nxt = lines[idx[k + 1]] if k + 1 < len(idx) else ""
        if _FOOT.search(prev) or _FOOT.search(nxt):
            drop.add(i)
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def _cleaner(clean):
    return clean_ext if clean == "ext" else clean_text


def fill(question, passage, mode, embed=None, clean=False, target=None):
    """passage = {'text','page'} → 본문만 바꾼 새 passage. clean=True면 기호 정리 후 남는 자리를 mode대로 채운다."""
    if mode == "none" and not clean:
        return passage
    _, pos = _load()
    i = pos.get((passage["text"][:500], passage["page"]))
    if i is None:
        return {**passage, "text": _cleaner(clean)(passage["text"]).strip()} if clean else passage
    prev, cur, nxt = _sides(i)
    if mode == "adapt":
        # run66 채움 배분 조정: 청크가 문단·항 중간에서 시작하면 앞쪽에, 문장 중간에서 끝나면 뒤쪽에 더 많이(70:30). 둘 다거나 둘 다 아니면 균등
        cut_head, cut_tail = not _starts_clean(prev, cur), not _ends_clean(cur)
        mode = "ratio:0.7" if cut_head and not cut_tail else "ratio:0.3" if cut_tail and not cut_head else "both"
    if clean:
        prev, cur, nxt = _cleaner(clean)(prev), _cleaner(clean)(cur), _cleaner(clean)(nxt)  # 이음매 공백은 남겨 두고 마지막에 한 번 더 정리한다
    if mode == "none":
        return {**passage, "text": cur.strip()[:MAX_LEN]}
    # target: 채울 목표 길이(기본 500자). run63은 정리 전 청크 길이로 두어 정리로 줄어든 만큼만 채운다
    need = min(target or MAX_LEN, MAX_LEN) - len(cur)
    if mode == "qwin":
        s, e = best_sentence(question, cur, embed)
        full = prev + cur + nxt
        mid = len(prev) + (s + e) // 2
        a = max(0, min(mid - MAX_LEN // 2, len(full) - MAX_LEN))
        return {**passage, "text": full[a:a + MAX_LEN]}
    if need <= 0:
        return {**passage, "text": cur.strip()[:MAX_LEN]} if clean else passage
    if mode == "back":
        f, b = 0, need
    elif mode == "front":
        f, b = need, 0
    elif mode == "sent":
        # 문장 경계 맞춤: 청크 앞뒤에서 잘린 문장을 먼저 끝까지 넣고(앞 → 뒤 순서), 남는 자리는 앞뒤 균등
        f0 = min(_to_boundary(prev, back=True), need)
        b0 = min(_to_boundary(nxt, back=False), need - f0)
        rest = need - f0 - b0
        f = min(f0 + rest // 2, len(prev))
        b = min(need - f, len(nxt))
        f = min(need - b, len(prev))
    else:
        share = float(mode.split(":")[1]) if mode.startswith("ratio:") else 0.5  # 앞쪽 몫(both = 0.5)
        f = min(int(need * share), len(prev))
        b = min(need - f, len(nxt))
        f = min(need - b, len(prev))
    head = prev[len(prev) - f:] if f else ""
    text = (head + cur + nxt[:b])[:MAX_LEN]
    return {**passage, "text": _cleaner(clean)(text).strip() if clean else text}


_START = re.compile(r"^(#|[-*•] |[|<\[(「『“\"]|제\s?\d+\s?(조|관|장)|[①-⑳]|\d{1,2}[.)]|[가-하][.)]|※)")
_END = re.compile(r"([.!?]|[.][)\]」』”\"]|[|>]|니다|습니다)$")


def _starts_clean(prev, cur):
    """청크가 문단·항의 시작에서 출발하는가: 조 제목·번호·기호로 시작하거나, 원문에서 줄 시작(앞 글이 줄바꿈으로 끝남)이면 참."""
    return bool(_START.match(cur.lstrip())) or not prev.strip() or prev.rstrip(" \t") .endswith("\n")


def _ends_clean(cur):
    """청크가 문장 끝에서 끝나는가."""
    return bool(_END.search(cur.rstrip()))


def build_top5(question, cands, mode="none", clean=False, dedup=None, embed=None):
    """순위대로 정렬된 후보(원문 청크 passage 목록)에서 제출용 5개를 만든다. 순위는 바꾸지 않되,
    dedup(0~1)이 있으면 '원문 청크 내용의 dedup 이상이 이미 고른 윗순위 passage에 들어 있는' 후보를 건너뛰고 다음 순위를 올린다.
    돌려주는 값: (passage 5개, 상위 5개 중 교체된 개수)"""
    from eval.judge import coverage
    kept, dropped, replaced = [], [], 0
    for rank, p in enumerate(cands):
        f = fill(question, p, mode, embed, clean)
        if dedup is not None and kept:
            own = _cleaner(clean)(p["text"]).strip() if clean else p["text"]
            if any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept):
                dropped.append(f)
                replaced += rank < 5
                continue
        kept.append(f)
        if len(kept) == 5:
            break
    if len(kept) < 5:
        kept += dropped[:5 - len(kept)]
    return kept, replaced


_enc = {}


def bge_embed(device="cuda"):
    """문장 임베딩 함수(bge-m3, 결과 캐시)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    if "m" not in _enc:
        _enc["m"] = SentenceTransformer("BAAI/bge-m3", device=device)
        _enc["m"].max_seq_length = 256
        _enc["c"] = {}

    def embed(texts):
        miss = [t for t in dict.fromkeys(texts) if t not in _enc["c"]]
        if miss:
            for t, v in zip(miss, _enc["m"].encode(miss, normalize_embeddings=True, batch_size=64)):
                _enc["c"][t] = v
        return np.stack([_enc["c"][t] for t in texts])
    return embed
