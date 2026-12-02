"""한 번에 바텀업·탑다운·홀드아웃을 평가하고 runs/<run>/self_eval.json에 저장한다 (모델은 한 번만 로드).
사용: python eval/run_all.py --run run02 --retriever eval.rerank_retriever:search_many
홀드아웃 결과는 self_eval.json의 '홀드아웃' 키에 들어가며, 후보 판정(candidate.py)에는 쓰지 않는다.
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved, print_report  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--retriever", default="eval.baseline_retriever:search_many")
    ap.add_argument("--quiet", action="store_true", help="틀린 질문 목록을 출력하지 않음(홀드아웃 보호)")
    a = ap.parse_args()
    mod, fn = a.retriever.split(":")
    search = getattr(importlib.import_module(mod), fn)
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    summary = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        t = time.time()
        ret = normalize_retrieved(search([i["question"] for i in items], k=5), t2p)
        metrics, details = evaluate(items, ret, ranges)
        if name == "홀드아웃" or a.quiet:  # 홀드아웃은 점수만 출력
            print(f"{name}: MRR@5 {metrics['MRR@5']:.4f} | Hit@1 {metrics['Hit@1']:.4f} | Hit@5 {metrics['Hit@5']:.4f} (n={metrics['n']}, {time.time() - t:.0f}초)")
        else:
            print_report(name, metrics, details, 0)
        summary[name] = {"metrics": metrics, "details": details,
                         "retrieved": [[{"page": p["page"], "text": p["text"]} for p in row] for row in ret]}
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "self_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out / "self_eval.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
