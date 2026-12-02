"""제출 파일 생성: 템플릿의 250개 질문을 파이프라인 입력으로만 쓰고, 검색 결과를 코드로 자동 생성한다.
사용: python eval/make_submission.py --run run02 --retriever eval.rerank_retriever:search_many
산출: runs/<run>/submission.json (+ 형식 검사)
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

CONTEST = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CONTEST))
from eval.make_run01 import check_format  # noqa: E402

TEMPLATE = CONTEST / "baseline" / "rag_baseline" / "submission_template.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--retriever", required=True)
    a = ap.parse_args()
    mod, fn = a.retriever.split(":")
    search = getattr(importlib.import_module(mod), fn)
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    ret = search([r["question"] for r in tpl], k=5)
    results = [{"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in row]}
               for r, row in zip(tpl, ret)]
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print("형식 검사:", "통과" if not errs else errs[:10], f"({size / 1024:.0f}KB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
