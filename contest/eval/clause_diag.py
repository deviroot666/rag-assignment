"""B. 특약 감지 진단(대회 질문 250개, 수정 없음, API·GPU 없음). 대회 질문은 입력으로만 쓰고 결과 파일에 질문 원문을 남기지 않는다(--show로 화면에만 출력).
5) '특약'이 들어간 질문 수 / 감지된 수 / 감지 안 된 수   6) 특약 8개별 감지 수   7) 가운뎃점·로마 숫자·띄어쓰기 때문에 실패하는 수
8) 수정안(꼬리표 뗀 기본 이름, NFKC + 공백·가운뎃점 제거 후 비교) 감지 수   9) 감지됐는데 상위 후보에 그 특약 청크가 없는 문항 수
사용: python -m eval.clause_diag [--show]
"""
import argparse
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
from eval.clause_filter import _SECTIONS, ALIASES, detect, detect_fuzzy  # noqa: E402

DOTS = "·ㆍ・･∙•‧"


def norm(t):
    t = unicodedata.normalize("NFKC", t)
    return re.sub(r"[\s" + DOTS + r"]", "", t)


def base_name(name):
    """수정안의 기본 이름: 괄호 꼬리표, 끝의 판 표시(A10, Ⅱ/II 등)를 떼고 NFKC + 공백·가운뎃점 제거."""
    n = re.sub(r"\(.*?\)", "", name)
    n = norm(n)
    return re.sub(r"(A\d+|[IVX]+)+$", "", n)


BASES = [(base_name(s["name"]), s) for s in _SECTIONS]


def detect_new(q):
    nq = norm(q)
    return [s for b, s in BASES if b in nq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    cands = json.loads((CONTEST / "runs/run39/cands_contest.json").read_text(encoding="utf-8"))
    print("특약 구획 이름(clause_map.json) → 현재 별칭 → 수정안 기본 이름")
    for (al, s), (b, _) in zip(ALIASES, BASES):
        print(f"  {s['name']!r} ({s['start']}~{s['end']}쪽) → {al!r} → {b!r}")
    n_word = n_exact = n_fuzzy = n_new = 0
    per = {s["name"]: Counter() for s in _SECTIONS}
    undet, dot_fail, roman_fail, space_fail, no_chunk5, no_chunk10, new_only, lost = [], 0, 0, 0, 0, 0, [], []
    for r in cands:
        q = r["question"]
        has = "특약" in q
        ex, fz, nw = detect(q), detect_fuzzy(q), detect_new(q)
        n_word += has
        n_exact += bool(ex)
        n_fuzzy += bool(fz)
        n_new += bool(nw)
        for s in fz:
            per[s["name"]]["현재 감지"] += 1
            per[s["name"]]["그중 정식 별칭 일치"] += s in ex
        for s in nw:
            per[s["name"]]["수정안 감지"] += 1
        if has and not fz:
            undet.append(q)
            for s in nw:
                per[s["name"]]["현재 실패(수정안으로는 감지)"] += 1
        if nw and not fz:
            new_only.append(q)
        if fz and not nw:
            lost.append(q)
        # 7: 원인별 (현재 정식 별칭 일치 실패 중, 해당 처리만 하면 일치하는 경우)
        qs = re.sub(r"\s+", "", q)
        if not ex:
            dot_fail += any(re.sub("[" + DOTS + "]", "", al) in re.sub("[" + DOTS + "]", "", qs) for al, _ in ALIASES)
            roman_fail += any(unicodedata.normalize("NFKC", al) in unicodedata.normalize("NFKC", qs) for al, _ in ALIASES)
        space_fail += any(al in qs for al, _ in ALIASES) and not any(al in q for al, _ in ALIASES)
        if fz:
            ins = [any(s["start"] <= p["page"] <= s["end"] for s in fz) for p in r["cands"]]
            no_chunk5 += not any(ins[:5])
            no_chunk10 += not any(ins)
    print(f"\n5) 대회 질문 250개: '특약'이 들어간 질문 {n_word} / 현재 감지(줄임말 포함) {n_fuzzy} (그중 정식 별칭 일치 {n_exact}) / '특약'이 있는데 감지 안 됨 {len(undet)}")
    print("6) 특약별 문항 수")
    for name, c in per.items():
        print(f"   {name}: 현재 감지 {c['현재 감지']} (정식 별칭 일치 {c['그중 정식 별칭 일치']}, 줄임말 {c['현재 감지'] - c['그중 정식 별칭 일치']}) | 현재 실패인데 수정안으로 감지 {c['현재 실패(수정안으로는 감지)']} | 수정안 감지 {c['수정안 감지']}")
    print(f"7) 정식 별칭 일치가 안 된 질문 중: 가운뎃점만 지우면 일치 {dot_fail}, NFKC(로마 숫자 등)만 적용하면 일치 {roman_fail} | 띄어쓰기를 지워야만 일치하는 질문(현재 방식은 이미 공백 제거) {space_fail}")
    print(f"8) 수정안(기본 이름, NFKC + 공백·가운뎃점 제거) 감지 {n_new} | 수정안으로만 감지 {len(new_only)} | 현재만 감지(줄임말 감지에 의존) {len(lost)}")
    print(f"9) 감지됐는데 그 특약 청크가 상위 5개에 없음 {no_chunk5} / 상위 10개에 없음 {no_chunk10} (감지 {n_fuzzy}문항 중, run39 순위)")
    if a.show:
        print("\n[감지 안 된 '특약' 질문]")
        for q in undet:
            print("  -", q)
        print("[현재만 감지]")
        for q in lost:
            print("  -", q, "→", [s["name"] for s in detect_fuzzy(q)])


if __name__ == "__main__":
    main()
