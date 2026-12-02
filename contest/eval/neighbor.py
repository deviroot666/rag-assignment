"""run06: 문맥 이웃 붙이기. 선택된 구간이 500자보다 짧으면 바로 뒤 청크의 겹치지 않는 부분을 이어 붙여 500자까지 채운다.
- 청크는 policy.pdf를 순서대로 자른 것이라 청크 i의 다음 글은 청크 i+1이다(겹침 100자는 건너뛴다).
- 쪽(page)은 원래 구간의 쪽을 유지한다. 순위·재순위는 건드리지 않고 최종 구간 본문만 바꾼다.
- 질문은 보지 않는다. 같은 입력에는 같은 결과가 나온다.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_LEN = 500
_st = {}


def _load():
    if not _st:
        chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
        chunks.sort(key=lambda c: c["id"])
        _st["chunks"] = chunks
        _st["pos"] = {c["text"][:500]: i for i, c in enumerate(chunks)}


def _overlap(a, b):
    """a의 꼬리와 b의 머리가 겹치는 최대 길이."""
    for n in range(min(len(a), len(b), 200), 4, -1):
        if a[-n:] == b[:n]:
            return n
    return 0


def extend(text, n_next=1):
    """구간 본문 text를 이웃 청크로 500자까지 채운다. 찾지 못하면 그대로 돌려준다."""
    _load()
    i = _st["pos"].get(text[:500])
    out = text
    while i is not None and len(out) < MAX_LEN and i + 1 < len(_st["chunks"]) and n_next > 0:
        nxt = _st["chunks"][i + 1]["text"]
        cur = _st["chunks"][i]["text"]
        add = nxt[_overlap(cur, nxt):]
        out = (out + ("\n" if not out.endswith("\n") else "") + add)[:MAX_LEN] if add else out
        i += 1
        n_next -= 1
    return out


def extend_all(retrieved):
    """[[{'text','page'}...]...] -> 같은 모양, 본문만 확장."""
    return [[{**p, "text": extend(p["text"])} for p in row] for row in retrieved]
