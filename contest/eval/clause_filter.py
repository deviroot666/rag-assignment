"""run09: 질문에 특약 이름이 들어 있으면 그 특약의 쪽 범위 구간을 앞세운다(오프라인, run07이 저장한 재순위 점수 사용).
- 특약 이름 목록은 질문이 아니라 policy.pdf 구조(clause_map.json의 구획 이름)에서 만든다.
- 별칭 규칙(코드 한 곳, 질문별 사전 없음): 구획 이름에서 공백을 지우고 끝의 'A10', 'Ⅱ' 같은 판 표시를 뗀 것.
  질문에서도 공백을 지운 뒤 별칭이 들어 있는지 본다. 보통약관·앞부분·별첨은 대상이 아니다.
- 일치하는 특약이 있으면 그 특약 쪽 범위의 후보를 재순위 점수순으로 먼저 놓고, 모자라면 나머지를 재순위 점수순으로 채운다.
사용: python eval/clause_filter.py [--pick N]
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.run_all import SETS  # noqa: E402

_SECTIONS = [s for s in json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
             if s["kind"] == "special"]


def _alias(name):
    n = re.sub(r"\s+", "", name)
    return re.sub(r"(A\d+|[ⅠⅡⅢⅣ])+$", "", n)


ALIASES = [(_alias(s["name"]), s) for s in _SECTIONS]


def detect(question):
    """질문에서 언급된 특약 구획 목록(없으면 빈 리스트)."""
    q = re.sub(r"\s+", "", question)
    return [s for a, s in ALIASES if a in q]


# run15: 줄임말 감지. 특약 이름(별칭)에서 '특약'을 뗀 핵심부 중 '한 특약에만 나오는' 부분 문자열을 자동으로 만든다.
_CORES = [(re.sub(r"특약$", "", a), s) for a, s in ALIASES]


def _unique_subs(minlen=2):
    subs = {}
    for core, s in _CORES:
        for i in range(len(core)):
            for j in range(i + minlen, len(core) + 1):
                subs.setdefault(core[i:j], set()).add(s["name"])
    return {k: v.pop() for k, v in subs.items() if len(v) == 1}


def _specific(subs):
    """흔한 단어(예: '보험료')를 뺀다: 약관 청크에서 그 특약 쪽 범위 밖 등장 수가 안 등장 수보다 많으면 버린다."""
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    texts = [(c["page"], re.sub(r"\s+", "", c["text"])) for c in chunks]
    rng = {s["name"]: (s["start"], s["end"]) for _, s in ALIASES}
    keep = {}
    for sub, name in subs.items():
        lo, hi = rng[name]
        ins = sum(t.count(sub) for p, t in texts if lo <= p <= hi)
        out = sum(t.count(sub) for p, t in texts if not lo <= p <= hi)
        if ins >= out:
            keep[sub] = name
    return keep


_UNIQ = _specific(_unique_subs())
_BY_NAME = {s["name"]: s for _, s in ALIASES}


def detect_fuzzy(question, window=20):
    """정확 일치가 없을 때만: 질문의 각 '특약' 앞 window 글자 안에서, 한 특약에만 나오는 가장 긴 부분 문자열로 특약을 고른다."""
    exact = detect(question)
    if exact:
        return exact
    q = re.sub(r"\s+", "", question)
    found = []
    for m in re.finditer("특약", q):
        w = q[max(0, m.start() - window):m.start()]
        best = ""
        for i in range(len(w)):
            for j in range(i + 2, len(w) + 1):
                sub = w[i:j]
                if sub in _UNIQ and len(sub) > len(best):
                    best = sub
        if best and _BY_NAME[_UNIQ[best]] not in found:
            found.append(_BY_NAME[_UNIQ[best]])
    return found


def rerank_filtered(question, cand, n, k=5, detector=None):
    cand = cand[:n]
    order = sorted(cand, key=lambda p: -p["score"])
    secs = (detector or detect)(question)
    if secs:
        inside = [p for p in order if any(s["start"] <= p["page"] <= s["end"] for s in secs)]
        rest = [p for p in order if p not in inside]
        order = inside + rest
    return [{"text": p["text"], "page": p["page"]} for p in order[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="run07")
    ap.add_argument("--pick", type=int, help="홀드아웃까지 볼 N(바텀업·탑다운으로 고른 값)")
    ap.add_argument("--ns", type=int, nargs="+", default=[30, 50])
    a = ap.parse_args()
    data = json.loads((HERE.parent / "runs" / a.cache / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    for n in a.ns:
        line = [f"N={n}"]
        for name, fname in SETS.items():
            if name == "홀드아웃" and n != a.pick:
                continue
            items = json.loads((HERE / fname).read_text(encoding="utf-8"))
            ret = normalize_retrieved([rerank_filtered(it["question"], row, n) for it, row in zip(items, data[name])], t2p)
            m, _ = evaluate(items, ret, ranges)
            hit = sum(bool(detect(it["question"])) for it in items)
            line.append(f"{name} MRR@5 {m['MRR@5']:.4f} Hit@1 {m['Hit@1']:.3f} Hit@5 {m['Hit@5']:.3f} (특약 감지 {hit}/{len(items)})")
        print(" | ".join(line))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
