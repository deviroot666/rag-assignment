"""0단계 진단: synth(기호 제거 정답)에서 run73 설정(배치 c + 5위 임베딩 1위)의 정답 순위 분포와 nano·base 1위 비교. 저장된 점수만 사용(새 모델 실행 없음).
사용: python -m eval.v3_stage0
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import K, Aux, arrange_c, by_score, load_questions  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import fill  # noqa: E402
from eval.select5 import select5  # noqa: E402


def run73_rows(split="synth"):
    """문항별 run73 구성과 부가 정보."""
    aux = Aux(split)
    out = []
    for key, q, it, rows in load_questions(split, "run54"):
        top = by_score(q, rows, [p["score"] for p in rows], k=K)
        bsc = [aux.get("base", key, p["ci"]) for p in top]
        b_order = by_score(q, top, bsc)
        order = arrange_c(q, top, bsc)
        emb_sorted = sorted(rows, key=lambda p: p["emb"])
        t5 = select5(q, order, "emb1", emb_top={"text": emb_sorted[0]["text"], "page": emb_sorted[0]["page"]})
        out.append(dict(key=key, q=q, it=it, rows=rows, top=top, bsc=bsc, b_order=b_order, order=order, t5=t5, emb_sorted=emb_sorted))
    return out, aux


def main():
    ranges = load_clause_ranges()
    R, _ = run73_rows()
    n = len(R)
    dist = {}
    same_n = same_ok = diff_n = diff_ok = 0
    d = dict(nano=0, base=0, both=0, none=0, c_right=0, c_could=0)
    up_pick = 0
    for r in R:
        it = r["it"]
        rank = next((i + 1 for i, p in enumerate(r["t5"]) if passage_ok(it, p, ranges)), None)
        r["rank"] = rank
        dist[rank] = dist.get(rank, 0) + 1
        n1, b1 = r["top"][0], r["b_order"][0]
        ok_n = passage_ok(it, fill("", n1, "both", None, "ext"), ranges)
        ok_b = passage_ok(it, fill("", b1, "both", None, "ext"), ranges)
        if n1 is b1:
            same_n += 1
            same_ok += rank == 1
            up_pick += rank == 1
        else:
            diff_n += 1
            diff_ok += rank == 1
            up_pick += ok_n or ok_b
            d["both" if ok_n and ok_b else "nano" if ok_n else "base" if ok_b else "none"] += 1
            if ok_n != ok_b:
                d["c_could"] += 1
                d["c_right"] += rank == 1
    lb = {1: 92.0, 2: 4.8, 3: 0.8, 4: 0.4, 5: 0.4, None: 1.6}
    print(f"## 0단계 (synth {n}문항, run73 설정)")
    print("a. 정답 순위 분포: " + " | ".join(f"{'5위 밖' if k is None else str(k) + '위'} {dist.get(k, 0)}문항 ({dist.get(k, 0) / n:.1%}, 리더보드 {lb[k]}%)" for k in (1, 2, 3, 4, 5, None)))
    print(f"b. nano 1위 = base 1위인 문항 {same_n} (Hit@1 {same_ok / same_n:.3f}) | 다른 문항 {diff_n} (Hit@1 {diff_ok / diff_n:.3f})")
    print(f"c. 다른 {diff_n}문항: 정답이 nano 1위만 {d['nano']}, base 1위만 {d['base']}, 둘 다 정답 {d['both']}, 둘 다 아님 {d['none']} | 한쪽만 정답인 {d['c_could']}문항 중 배치 c가 맞는 쪽을 고른 수 {d['c_right']}")
    h1 = dist.get(1, 0) / n
    print(f"d. 상한 Hit@1: 현재 {h1:.3f} | 둘이 다를 때 항상 맞는 쪽 {up_pick / n:.3f} | 1·2위를 항상 맞게 바꿈 {(dist.get(1, 0) + dist.get(2, 0)) / n:.3f} | 3위 안에서 항상 맞게 고름 {(dist.get(1, 0) + dist.get(2, 0) + dist.get(3, 0)) / n:.3f}")
    mrr = sum(1 / r["rank"] for r in R if r["rank"]) / n
    print(f"   참고: synth MRR@5 {mrr:.4f}, Hit@5 {1 - dist.get(None, 0) / n:.3f} | 리더보드 run73 0.9485 / Hit@1 0.920 / Hit@5 0.984")
    # 2위에 정답이 있는 문항의 성격
    r2 = [r for r in R if r["rank"] == 2]
    adj = sum(abs(r["order"][0]["ci"] - r["order"][1]["ci"]) == 1 for r in r2)
    dif = sum(r["top"][0] is not r["b_order"][0] for r in r2)
    print(f"   정답이 2위인 {len(r2)}문항: 1·2위가 이웃 청크 {adj}, nano·base 1위가 달랐던 문항 {dif}")


if __name__ == "__main__":
    main()
