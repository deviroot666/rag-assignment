"""'한쪽만 정답' 문항 수가 0단계 c(26문항)와 4B 심판 시험(34문항)에서 왜 다른지 확인한다. synth 242문항, run73 설정. API·GPU 없음.
 0단계 c  : nano 1위 청크와 base 1위 청크(각자 채운 본문)의 정답 여부를 비교 → 한쪽만 정답
 4B 심판  : run73 최종 1위·2위 passage의 정답 여부를 비교 → 한쪽만 정답
사용: python -m eval.v3_onesided
"""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import K, by_score, load_questions  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import fill  # noqa: E402
from eval.v3_judge import aux73, build  # noqa: E402


def main():
    ranges = load_clause_ranges()
    aux = aux73("synth")
    res = build("synth", aux=aux)
    qs = {key: rows for key, _, _, rows in load_questions("synth", "run54")}
    tab = Counter()
    second = Counter()
    for key, q, it, t5, info in res:
        if not info["differ"]:
            continue
        rows = qs[key]
        top = by_score(q, rows, [p["score"] for p in rows], k=K)
        b1 = by_score(q, top, [aux.get("base", key, p["ci"]) for p in top])[0]
        n1 = top[0]
        ok_n = passage_ok(it, fill("", n1, "both", None, "ext"), ranges)
        ok_b = passage_ok(it, fill("", b1, "both", None, "ext"), ranges)
        s0 = "둘 다 정답" if ok_n and ok_b else "한쪽만 정답" if ok_n != ok_b else "둘 다 아님"
        a, b = info["src"]
        if a is None or b is None:
            s1 = "원문 청크 못 찾음(대상 아님)"
        else:
            o1, o2 = passage_ok(it, t5[0], ranges), passage_ok(it, t5[1], ranges)
            s1 = "둘 다 정답" if o1 and o2 else "한쪽만 정답" if o1 != o2 else "둘 다 아님"
            # 최종 2위가 두 모델의 1위 중 하나인가(중복 교체로 밀려났는가)
            second[(s0, s1, "2위 = 다른 모델의 1위" if b["ci"] in (n1["ci"], b1["ci"]) and a["ci"] in (n1["ci"], b1["ci"]) else "2위가 다른 후보로 바뀜(중복 70% 교체)")] += 1
        tab[(s0, s1)] += 1
    print(f"nano 1위 ≠ base 1위인 문항 {sum(tab.values())}개")
    print("0단계 c 기준(두 모델의 1위 청크) × 4B 심판 기준(run73 최종 1·2위 passage):")
    for (s0, s1), n in sorted(tab.items()):
        print(f"  {s0:8s} × {s1:20s} {n}")
    print(f"0단계 c의 한쪽만 정답 {sum(n for (s0, _), n in tab.items() if s0 == '한쪽만 정답')} | 4B 심판의 한쪽만 정답 {sum(n for (_, s1), n in tab.items() if s1 == '한쪽만 정답')}")
    print("최종 2위의 출처:")
    for k, n in sorted(second.items()):
        print("  ", " × ".join(k), n)


if __name__ == "__main__":
    main()
