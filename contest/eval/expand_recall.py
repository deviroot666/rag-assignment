"""run30 1단계 비교: doc2query 붙인 위계 임베딩(e5-small)이 후보 Recall@5/10/30/50과 단독 MRR@5를 올리는지 본다.
변형: path(기준, run10과 같음) / sum / q / both. 5개 평가셋 모두 출력(synth는 Haiku가 청크에서 만든 셋이라 편향 주의).
사용: python eval/expand_recall.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import expand_index  # noqa: E402
from eval.embed_recall import KS, SETS, evaluate_scores  # noqa: E402
from eval.evaluate import load_clause_ranges  # noqa: E402


def main():
    sets = {s: json.loads((HERE / f).read_text(encoding="utf-8")) for s, f in SETS.items()}
    qbs = {s: [i["question"] for i in items] for s, items in sets.items()}
    ranges = load_clause_ranges()
    exp = json.loads((HERE / "doc_expand.json").read_text(encoding="utf-8"))
    print(f"확장 청크 {len(exp)}개 | Recall@{'/'.join(map(str, KS))} (특약 범위 우선 적용) + 단독 MRR@5", flush=True)
    for v in ("path", "sum", "q", "both"):
        st = expand_index.load(v)
        sc = {s: st["model"].encode(["query: " + q for q in qs], normalize_embeddings=True) @ st["emb"].T for s, qs in qbs.items()}
        evaluate_scores(f"e5-small+위계+{v}", sc, st["chunks"], sets, ranges)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
