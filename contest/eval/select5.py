"""run54~59: 재순위 점수로 정렬된 후보에서 제출용 5개를 고르는 방식 모음(API·GPU 없음).
공통: 중복 교체 70%(원문 청크 내용의 70% 이상이 이미 고른 윗순위 passage에 있으면 건너뜀) + 확장 기호 정리 + 앞뒤 균등 채움.
 base      : 점수순 그대로 (run54)
 diverse   : 구간 다양화 — 같은 조(구획 + 조 제목)에서 최대 2개까지만 고르고 그 뒤는 다른 조의 후보를 올린다 (run55)
 emb1      : 임베딩 1위 끼우기 — 임베딩 검색 1위 청크가 5개 안에 없으면 5번째 자리에 넣는다 (run56)
 both      : diverse + emb1 (run57)
'구간 다양화'와 '임베딩 1위 끼우기'의 세부 규칙은 지시에 없어 위와 같이 정했다(runs.md에 명시).
"""
import json
from pathlib import Path

from eval.fill import _cleaner, _load, fill
from eval.judge import coverage

HERE = Path(__file__).resolve().parent
_meta = {}


def _jo(ci):
    if not _meta:
        _meta["m"] = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    m = _meta["m"][ci]
    return (m["section"], m["jo"]) if m.get("jo") else ("청크", ci)  # 조 정보가 없는 청크는 제한하지 않는다


def _ov(a, b):
    """두 passage의 2-gram 겹침(교집합 / 짧은 쪽)."""
    from eval.judge import bigrams
    x, y = bigrams(a), bigrams(b)
    return sum(min(c, y[k]) for k, c in x.items()) / max(1, min(sum(x.values()), sum(y.values())))


SYM = None  # run76: 채운 passage끼리 이 비율 이상 겹치면 건너뜀(대칭 중복 교체). None이면 끔


def select5(question, cands, mode="base", dedup=0.7, clean="ext", per_jo=2, emb_top=None):
    """cands: 점수순 원문 청크 [{text, page, (ci)}]. emb_top: 임베딩 1위 청크 {text, page}. 돌려주는 값: passage 5개."""
    _, pos = _load()
    cl = _cleaner(clean)
    kept, dropped, jo_cnt = [], [], {}
    for p in cands:
        f = fill(question, p, "both", None, clean)
        own = cl(p["text"]).strip()
        if kept and any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept):
            dropped.append(f)
            continue
        if SYM is not None and kept and any(_ov(f["text"], k["text"]) >= SYM - 1e-12 for k in kept):
            dropped.append(f)
            continue
        if mode in ("diverse", "both"):
            j = _jo(pos[(p["text"][:500], p["page"])])
            if jo_cnt.get(j, 0) >= per_jo:
                dropped.append(f)
                continue
            jo_cnt[j] = jo_cnt.get(j, 0) + 1
        kept.append(f)
        if len(kept) == 5:
            break
    kept += dropped[:5 - len(kept)]
    if mode in ("emb1", "both") and emb_top is not None:
        e = fill(question, emb_top, "both", None, clean)
        own = cl(emb_top["text"]).strip()
        if not any(coverage(own, k["text"]) >= dedup - 1e-12 for k in kept) and not (SYM is not None and any(_ov(e["text"], k["text"]) >= SYM - 1e-12 for k in kept[:4])):
            kept = kept[:4] + [e]
    return kept
