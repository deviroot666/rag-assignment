"""C. 대회 질문 250개만 재순위한다(자체 셋은 돌리지 않음). final_retriever 설정(FR_*)을 그대로 쓰고, 후보 전체의 재순위 점수를 저장한다.
- runs/<run>/scores_contest.json : 질문별 후보 전체(N개)의 KURE 원점수(ci = chunks_baseline.json을 id 순으로 정렬한 위치)
- runs/<run>/cands_contest.json  : 최종 순위 상위 FR_CAND_KEEP개 원문 청크 → rebuild_submission.py로 제출 파일 생성
특약이 감지된 질문은 그 특약 쪽 범위 청크가 먼저 후보에 들어가므로, N이 범위 청크 수보다 크면 범위 전체가 후보에 포함된다. 둘 다 대회 질문이 들어 있어 git 제외. API 호출 없음.
사용: FR_EMBED=BAAI/bge-m3 FR_VARIANT=plain FR_N=300 FR_RERANK_PREFIX=1 FR_CAND_KEEP=20 python eval/contest_rerank.py --run run54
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
from eval import final_retriever as fr  # noqa: E402
from eval.make_submission import TEMPLATE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    t0 = time.time()
    fr.search_many([r["question"] for r in tpl], k=5)
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cc = [{"id": r["id"], "question": r["question"], "cands": [{"text": p["text"], "page": p["page"]} for p in c]} for r, c in zip(tpl, fr.LAST_CANDS)]
    (out / "cands_contest.json").write_text(json.dumps(cc, ensure_ascii=False), encoding="utf-8")
    sc = [{"id": r["id"], "question": r["question"], "cands": c} for r, c in zip(tpl, fr.LAST_FULL)]
    (out / "scores_contest.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
    print(f"완료 {time.time() - t0:.0f}초 | 질문 {len(tpl)}개, 후보 N={fr.N}, 상위 {fr.CAND_KEEP}개 저장 → {out}", flush=True)


if __name__ == "__main__":
    main()
