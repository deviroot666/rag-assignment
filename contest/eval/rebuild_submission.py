"""저장된 대회 후보(runs/<src>/cands_contest.json: 질문별 최종 순위 상위 10개 원문 청크)로 제출 파일을 다시 만든다.
검색·재순위(GPU)를 다시 돌리지 않으므로 몇 초면 끝난다. 본문만 바꾸는 실험(이웃 채움 등)에 쓴다. 순위는 건드리지 않는다.
사용: python -m eval.rebuild_submission --src run39 --run run40 --fill front
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import bge_embed, build_top5  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fill", default="none", choices=["none", "back", "front", "both", "qwin"])
    ap.add_argument("--clean", action="store_true", help="기호 정리(<br>, | → 공백, 연속 공백 한 칸) 후 채움")
    ap.add_argument("--ext", action="store_true", help="확장 기호 정리(머리글·바닥글·마크다운·HTML 태그 등)까지 적용")
    ap.add_argument("--dedup", type=float, help="윗순위 passage에 원문 청크 내용이 이 비율 이상 들어 있으면 다음 순위 후보로 교체")
    a = ap.parse_args()
    t0 = time.time()
    cands = json.loads((CONTEST / "runs" / a.src / "cands_contest.json").read_text(encoding="utf-8"))
    embed = bge_embed() if a.fill == "qwin" else None
    results, replaced = [], 0
    for r in cands:
        top, n = build_top5(r["question"], r["cands"], a.fill, "ext" if a.ext else a.clean, a.dedup, embed)
        replaced += n
        results.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in top]})
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print("형식 검사:", "통과" if not errs else errs[:10], f"({size / 1024:.0f}KB, {time.time() - t0:.1f}초) → {path}"
          + (f" | 상위 5개 중 교체 {replaced}개" if a.dedup is not None else ""))


if __name__ == "__main__":
    main()
