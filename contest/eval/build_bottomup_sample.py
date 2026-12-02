"""바텀업 평가셋 후보 추출: baseline 청크에서 목차·간지·머리글·150자 미만을 제외하고 seed 고정으로 80개 추출.
보통약관 40개(균등 랜덤) + 특약 40개(특약별 쪽 수 비례 배분). 앞부분(고객안내·가이드북)·별첨은 제외.
실행: python eval/build_bottomup_sample.py  -> eval/bottomup_sample.json
"""
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 42
MIN_LEN = 150
ALLOC = {  # 특약별 추출 개수 (합 40)
    "보철치료보장특약A10": 9, "크라운치료보장특약A10": 9, "특정임플란트치조골이식술치료보장특약A10": 10,
    "보험금 대리청구 지정서비스특약Ⅱ": 2, "신한단체취급보험료할인특약Ⅱ": 1, "장애인전용보험전환특약": 2,
    "특정신체부위·질병보장제한부 인수특약": 4, "표준하체인수특약": 3,
}
MAIN_N = 40


def section_of(page, sections):
    for s in sections:
        if s["start"] <= page <= s["end"]:
            return s
    return None


def eligible(text: str) -> bool:
    t = text.strip()
    if len(t) < MIN_LEN:
        return False
    if re.search(r"약\s*관\s*목\s*차|목\s*차\s*$", t[:60]):          # 목차
        return False
    if re.search(r"SHINHAN LIFE\s*\d+\s*\n+\s*\d{10,}", t) and len(t) < 250:   # 간지
        return False
    body = re.sub(r"(ThePride|SHINHAN LIFE|\d{12,}|[|\-#*`<>/br\s\d])", "", t)  # 머리글·표 구분선·숫자 제거 후 본문 길이
    if len(body) < 100:
        return False
    if t.count("|---") and len(re.findall(r"[가-힣]", t)) < 60:       # 거의 숫자뿐인 표 조각
        return False
    return True


def main():
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    sections = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
    pool = {}
    for c in chunks:
        s = section_of(c["page"], sections)
        if s and s["kind"] in ("main", "special") and eligible(c["text"]):
            pool.setdefault(s["name"], []).append({**c, "section": s["name"], "kind": s["kind"]})
    rng = random.Random(SEED)
    picked = []
    picked += rng.sample(pool["보통약관"], MAIN_N)
    for name, n in ALLOC.items():
        picked += rng.sample(pool[name], n)
    out = [{"no": i + 1, **c} for i, c in enumerate(picked)]
    (HERE / "bottomup_sample.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("후보 풀:", {k: len(v) for k, v in pool.items()})
    print("추출:", len(out))


if __name__ == "__main__":
    main()
