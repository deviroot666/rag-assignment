"""제출 실행: 자체 평가셋 5개와 대회 질문 250개를 final_retriever로 한 번에 검색한다.
- 자체 평가셋 점수를 출력해 오프라인 실험 점수와 같은지 확인한다(재현 확인).
- runs/<run>/submission.json(형식 검사)과 runs/<run>/cands_contest.json(대회 질문별 상위 후보, Opus 재순위 입력)을 만든다. 둘 다 git 제외.
설정은 final_retriever의 환경 변수(FR_*)로 준다. run22:
  FR_EMBEDS="BAAI/bge-m3:plain,intfloat/multilingual-e5-small:path" FR_N=50 FR_BETA=0.1 FR_BONUS=0.3 python eval/run_final.py --run run22
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval import final_retriever as fr  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.make_submission import TEMPLATE  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    sets = {k: json.loads((HERE / f).read_text(encoding="utf-8")) for k, f in SETS.items()}
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [i["question"] for v in sets.values() for i in v] + [r["question"] for r in tpl]
    ret = fr.search_many(qs, k=5)
    cands = list(fr.LAST_CANDS)
    full = list(fr.LAST_FULL)
    ranges, pos = load_clause_ranges(), 0
    for k, items in sets.items():
        m, _ = evaluate(items, ret[pos:pos + len(items)], ranges)
        print(f"{k} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}", flush=True)
        pos += len(items)
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    results = [{"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in row]} for r, row in zip(tpl, ret[pos:])]
    path = out / "submission.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print("형식 검사:", "통과" if not errs else errs[:10], f"({size / 1024:.0f}KB)", flush=True)
    cc = [{"id": r["id"], "question": r["question"], "cands": [{"text": p["text"], "page": p["page"]} for p in c]}
          for r, c in zip(tpl, cands[pos:])]
    (out / "cands_contest.json").write_text(json.dumps(cc, ensure_ascii=False), encoding="utf-8")
    print(f"후보 저장: {out / 'cands_contest.json'} (질문당 {fr.CAND_KEEP}개)", flush=True)
    # 후보 전체(N개)의 재순위 점수: ci는 chunks_baseline.json을 id 순으로 정렬한 위치. 대회 질문이 들어 있어 git 제외
    sc = [{"id": r["id"], "question": r["question"], "cands": c} for r, c in zip(tpl, full[pos:])]
    (out / "scores_contest.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
    print(f"점수 저장: {out / 'scores_contest.json'} (질문당 후보 {len(full[pos]) if full[pos:] else 0}개)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
