"""후보 누락 7문항: 정답을 담는 청크(passage_ok)가 bge-m3 임베딩 순위(특약 지정 시 특약 범위 우선) 몇 위인지, 그리고 원인 유형을 본다. 호출 없음, GPU 임베딩."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from sentence_transformers import SentenceTransformer
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.rerank_embed_sweep import SETS
chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
ranges = load_clause_ranges()
items = {(n, it["qid"]): it for n, f in SETS.items() for it in json.loads((HERE / f).read_text(encoding="utf-8"))}
fails = [c for c in json.loads((CONTEST / "runs/run34_sonnet/fail_cases.json").read_text(encoding="utf-8")) if "누락" in c["kind"] or "없음" in c["kind"]]
em = SentenceTransformer("BAAI/bge-m3", device="cuda")
em.max_seq_length = 512
emb = em.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=16)
for c in fails:
    it = items[(c["set"], c["qid"])]
    s = em.encode([it["question"]], normalize_embeddings=True) @ emb.T
    order = list(np.argsort(-s[0], kind="stable"))
    secs = detect_fuzzy(it["question"])
    if secs:
        inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
        order = inside + [i for i in order if i not in set(inside)]
    ok = [r for r, i in enumerate(order, 1) if passage_ok(it, {"text": chunks[i]["text"][:500], "page": chunks[i]["page"]}, ranges)]
    print(c["set"], c["qid"], c["kind"], "정답 청크 수", len(ok), "임베딩 순위(최고)", ok[:3], "| 특약감지", bool(secs), "|", it["question"][:40])
