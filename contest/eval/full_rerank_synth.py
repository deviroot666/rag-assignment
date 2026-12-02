"""synth 242문항 × 청크 772개 전부를 KURE-nano로 채점한다(run68과 같은 입력: 위계 접두어 + 확장 정리 본문). 구역 합산(기능 1)을 synth에서 평가하려는 용도. API 없음.
문항 단위로 runs/synth_full/full_scores.jsonl에 이어 쓴다(끊겨도 다시 실행하면 남은 문항만). seed 42 고정.
사용: python -m eval.full_rerank_synth
"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import _load, clean_ext
from eval.full_rerank import load_scores
from eval.path_index import _prefix

out = CONTEST / "runs" / "synth_full"
out.mkdir(parents=True, exist_ok=True)
f = out / "full_scores.jsonl"
items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
chunks, _ = _load()
meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
done = load_scores(f)
todo = [it for it in items if it["qid"] not in done]
print(f"남은 문항 {len(todo)}/{len(items)}", flush=True)
if todo:
    import torch
    from sentence_transformers import CrossEncoder
    torch.manual_seed(42)
    ce = CrossEncoder("nlpai-lab/KURE-Reranker-nano", device="cuda", max_length=512)
    docs = [_prefix(m, "path") + clean_ext(c["text"][:500]).strip() for c, m in zip(chunks, meta)]
    t0 = time.time()
    with open(f, "a", encoding="utf-8") as w:
        for n, it in enumerate(todo, 1):
            sc = ce.predict([(it["question"], d) for d in docs], batch_size=16, show_progress_bar=False)
            w.write(json.dumps({"id": it["qid"], "scores": [round(float(x), 4) for x in sc]}) + "\n")
            w.flush()
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} ({el:.0f}초, 남은 예상 {el / n * (len(todo) - n) / 60:.0f}분)", flush=True)
print("SCORE DONE", flush=True)
