"""홀드아웃 평가셋 후보 추출: seed 7, 기존 바텀업(eval_set.json)에서 쓴 청크와 겹치지 않게 60개.
보통약관 30 + 특약 30(쪽 수 비례). 튜닝 중에는 보지 않고 최종 후보 확인에만 쓴다.
실행: python eval/build_holdout_sample.py -> eval/holdout_sample.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.build_bottomup_sample import eligible, section_of  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 7
ALLOC = {"보철치료보장특약A10": 7, "크라운치료보장특약A10": 7, "특정임플란트치조골이식술치료보장특약A10": 8,
         "보험금 대리청구 지정서비스특약Ⅱ": 2, "신한단체취급보험료할인특약Ⅱ": 0, "장애인전용보험전환특약": 2,
         "특정신체부위·질병보장제한부 인수특약": 3, "표준하체인수특약": 1}
MAIN_N = 30


def main():
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    sections = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
    used = {o["source_chunk"] for o in json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))}
    pool = {}
    for c in chunks:
        s = section_of(c["page"], sections)
        if s and s["kind"] in ("main", "special") and c["id"] not in used and eligible(c["text"]) \
                and "�" not in c["text"]:  # 파서가 깨뜨린 청크는 제외
            pool.setdefault(s["name"], []).append({**c, "section": s["name"], "kind": s["kind"]})
    rng = random.Random(SEED)
    picked = rng.sample(pool["보통약관"], MAIN_N)
    for name, n in ALLOC.items():
        if n:  # 단체취급특약은 파서가 글자를 깨뜨려 후보가 없어 제외
            picked += rng.sample(pool[name], n)
    out = [{"no": i + 1, **c} for i, c in enumerate(picked)]
    (HERE / "holdout_sample.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("추출:", len(out), "| 합계 확인:", MAIN_N + sum(ALLOC.values()))


if __name__ == "__main__":
    main()
