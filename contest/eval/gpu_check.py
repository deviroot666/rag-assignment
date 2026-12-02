"""GPU 재순위가 run02(CPU)와 같은 점수를 내는지 확인한다. 후보는 path_index 원문 임베딩 Top-30, 재순위만 RERANK_DEVICE로 바꾼다.
기준(run02, CPU): 바텀업 0.8281/0.750/0.925, 탑다운 0.8900/0.800/1.000. 사용: RERANK_DEVICE=cuda python eval/gpu_check.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["EMBED_VARIANT"] = "plain"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import path_index  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402
from eval.rerank_retriever import _model  # noqa: E402

ce, ranges, t2p = _model(), load_clause_ranges(), load_text_to_page()
print("재순위 장치:", ce.model.device, flush=True)
for name, f in (("바텀업", "eval_set.json"), ("탑다운", "eval_set_topdown.json")):
    items = json.loads((HERE / f).read_text(encoding="utf-8"))
    qs = [i["question"] for i in items]
    t = time.time()
    cands = path_index.search_many(qs, k=30)
    pairs = [(q, p["text"]) for q, pl in zip(qs, cands) for p in pl]
    sc = ce.predict(pairs, batch_size=16, show_progress_bar=False)
    ret, i = [], 0
    for pl in cands:
        s = sc[i:i + len(pl)]
        i += len(pl)
        ret.append([pl[j] for j in sorted(range(len(pl)), key=lambda j: -float(s[j]))[:5]])
    m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
    print(f"{name} MRR@5 {m['MRR@5']:.4f} Hit@1 {m['Hit@1']:.3f} Hit@5 {m['Hit@5']:.3f} ({time.time() - t:.0f}초)", flush=True)
