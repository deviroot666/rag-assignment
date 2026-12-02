"""run06 평가: run02가 저장한 Top-5(runs/run02/self_eval.json)에 이웃 붙이기만 적용해 다시 채점한다(모델 재실행 없음).
사용: python eval/run_neighbor.py --base run02 --run run06
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, load_text_to_page, print_report  # noqa: E402
from eval.neighbor import extend_all  # noqa: E402
from eval.run_all import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="run02")
    ap.add_argument("--run", default="run06")
    a = ap.parse_args()
    base = json.loads((HERE.parent / "runs" / a.base / "self_eval.json").read_text(encoding="utf-8"))
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    summary = {}
    for name, fname in SETS.items():
        items = json.loads((HERE / fname).read_text(encoding="utf-8"))
        ret = normalize_retrieved(extend_all(base[name]["retrieved"]), t2p)
        metrics, details = evaluate(items, ret, ranges)
        print(f"{name}: MRR@5 {metrics['MRR@5']:.4f} | Hit@1 {metrics['Hit@1']:.4f} | Hit@5 {metrics['Hit@5']:.4f} (n={metrics['n']})")
        summary[name] = {"metrics": metrics, "details": details,
                         "retrieved": [[{"page": p["page"], "text": p["text"]} for p in row] for row in ret]}
    out = HERE.parent / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "self_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out / "self_eval.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
