"""제출 후보 판정: 바텀업·탑다운 자체 MRR@5가 모두 직전 제출 대비 +0.03 이상이면 '제출 후보'.
사용: python eval/candidate.py --prev run01 --new run02   (runs/<run>/self_eval.json 비교)
제출은 사용자가 직접 하며, 이 스크립트는 후보 여부와 점수 변화만 출력한다.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARGIN = 0.03


def load(run):
    return json.loads((ROOT / "runs" / run / "self_eval.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev", required=True, help="직전에 제출한 run")
    ap.add_argument("--new", required=True, help="후보로 검토할 run")
    a = ap.parse_args()
    prev, new = load(a.prev), load(a.new)
    ok = True
    for name in ("바텀업", "탑다운"):
        p, n = prev[name]["metrics"], new[name]["metrics"]
        d = n["MRR@5"] - p["MRR@5"]
        ok &= d >= MARGIN - 1e-12
        print(f"{name}: MRR@5 {p['MRR@5']:.4f} -> {n['MRR@5']:.4f} ({d:+.4f}) | "
              f"Hit@1 {p['Hit@1']:.3f} -> {n['Hit@1']:.3f} | Hit@5 {p['Hit@5']:.3f} -> {n['Hit@5']:.3f}")
    print(f"판정: {'제출 후보 (두 평가셋 모두 +%.2f 이상)' % MARGIN if ok else '제출 후보 아님 (한쪽 이상 +%.2f 미만)' % MARGIN}")


if __name__ == "__main__":
    main()
