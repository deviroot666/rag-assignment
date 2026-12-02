"""run05: 조항 단위 청킹. policy.pdf 구조(제N조 제목 줄)만 이용하고 질문은 보지 않는다.
- 쪽 머리말·꼬리말(회사명 쪽번호, 일련번호)을 지운다.
- '제N조(의M) 제목' 줄에서 조항을 나눈다. 목차 줄(한 줄에 '제N조'가 여럿)은 제목으로 보지 않는다.
- 조항이 500자를 넘으면 문단 경계에서 나누고, 각 조각 맨 앞에 '제N조 제목'을 붙인다(조각당 500자 이내).
- 청크의 쪽은 청크가 시작하는 문단의 쪽이다.
사용: python eval/clause_chunker.py  -> eval/chunks_clause.json
"""
import json
import re
import sys
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent
MAX_LEN = 500
HEAD_RE = re.compile(r"^[#\-\*\s]*(제\s*\d+\s*조(?:의\s*\d+)?)\s*[\(\[]?\s*([^\n]{1,40}?)[\)\]]?\s*$")
NOISE_RE = re.compile(r"^(SHINHAN LIFE\s*\d+|ThePride\S*\s*\d+|\d{12,})\s*$")


def _lines(pages):
    out = []
    for pg in pages:
        for ln in pg["text"].split("\n"):
            s = ln.strip()
            if NOISE_RE.match(s):
                continue
            out.append((pg["page"], ln.rstrip()))
    return out


def _heading(line):
    s = line.strip()
    if len(re.findall(r"제\s*\d+\s*조", s)) != 1:
        return None
    m = HEAD_RE.match(s)
    if not m or s.endswith(("다.", "다", "요.", "요", "니다")):
        return None
    return re.sub(r"\s+", "", m.group(1)) + " " + m.group(2).strip()


def _paragraphs(lines):
    """(page, text) 문단 목록. 빈 줄 또는 ①②③ / 1. 2. 로 시작하는 줄에서 문단을 나눈다."""
    paras, cur, cur_page = [], [], None
    for page, ln in lines:
        s = ln.strip()
        starts = bool(re.match(r"^[-\*\s]*([①-⑳]|\d+\.\s)", s))
        if not s or starts:
            if cur:
                paras.append((cur_page, "\n".join(cur)))
                cur, cur_page = [], None
        if s:
            if cur_page is None:
                cur_page = page
            cur.append(ln.strip())
    if cur:
        paras.append((cur_page, "\n".join(cur)))
    return paras


def _pack(head, paras):
    """문단을 500자(머리 제목 포함) 이내로 묶는다."""
    prefix = (head + "\n") if head else ""
    budget = MAX_LEN - len(prefix)
    splitter = RecursiveCharacterTextSplitter(chunk_size=budget, chunk_overlap=50)
    pieces, cur, cur_page = [], "", None
    for page, text in paras:
        for part in ([text] if len(text) <= budget else splitter.split_text(text)):
            if cur and len(cur) + 1 + len(part) > budget:
                pieces.append((cur_page, prefix + cur))
                cur, cur_page = "", None
            if cur_page is None:
                cur_page = page
            cur = (cur + "\n" + part) if cur else part
    if cur:
        pieces.append((cur_page, prefix + cur))
    return pieces


def build_chunks():
    pages = json.loads((HERE / "pages_text.json").read_text(encoding="utf-8"))
    lines = _lines(pages)
    sections, head, buf = [], "", []
    for page, ln in lines:
        h = _heading(ln)
        if h:
            if buf:
                sections.append((head, buf))
            head, buf = h, []
        else:
            buf.append((page, ln))
    if buf:
        sections.append((head, buf))
    chunks = []
    for head, buf in sections:
        for page, text in _pack(head, _paragraphs(buf)):
            if text.strip():
                chunks.append({"id": f"k{len(chunks):05d}", "page": page, "text": text})
    return chunks


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ch = build_chunks()
    (HERE / "chunks_clause.json").write_text(json.dumps(ch, ensure_ascii=False), encoding="utf-8")
    lens = sorted(len(c["text"]) for c in ch)
    print(f"청크 {len(ch)}개 | 최대 {lens[-1]} | 중앙값 {lens[len(lens) // 2]} | 100자 미만 {sum(l < 100 for l in lens)}개")
    print("제목 있는 청크:", sum(bool(re.match(r'^제\d+조', c['text'])) for c in ch))
