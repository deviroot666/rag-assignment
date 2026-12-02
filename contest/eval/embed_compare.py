"""임베딩 모델 교체 비교: 재순위 없이 후보 Top-N 정답 포함률(원문 청크, plain)을 평가셋별로 본다.
사용: python eval/embed_compare.py --models intfloat/multilingual-e5-small BAAI/bge-m3 [--n 30] [--device cuda]
임베딩 캐시: eval/embcmp_<모델이름>.npy (git 제외 대상, 청크 수가 같으면 재사용)
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json",
        "탑다운2": "eval_set_topdown2.json", "synth": "eval_set_synth.json"}


def prefixes(name):
    # e5 계열만 query/passage 접두어를 쓴다. bge-m3 등은 접두어 없음
    return ("query: ", "passage: ") if "e5" in name.lower() else ("", "")


def main():
    import numpy as np
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    ranges = load_clause_ranges()
    sets = {k: json.loads((HERE / f).read_text(encoding="utf-8")) for k, f in SETS.items()}
    for name in a.models:
        qp, pp = prefixes(name)
        model = SentenceTransformer(name, device=a.device)
        model.max_seq_length = min(model.max_seq_length or 512, 512)
        cache = HERE / ("embcmp_" + name.replace("/", "_") + ".npy")
        if cache.exists() and np.load(cache).shape[0] == len(chunks):
            emb = np.load(cache)
        else:
            emb = model.encode([pp + c["text"] for c in chunks], normalize_embeddings=True, batch_size=16)
            np.save(cache, emb)
        row = []
        for sname, items in sets.items():
            q = model.encode([qp + i["question"] for i in items], normalize_embeddings=True)
            sims = q @ emb.T
            hit = 0
            for it, s in zip(items, sims):
                idx = np.argsort(-s, kind="stable")[:a.n]
                hit += any(passage_ok(it, {"text": chunks[i]["text"][:500], "page": chunks[i]["page"]}, ranges) for i in idx)
            row.append(f"{sname} {hit / len(items):.3f}")
        print(f"{name} Top-{a.n} 포함률: " + " | ".join(row), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
