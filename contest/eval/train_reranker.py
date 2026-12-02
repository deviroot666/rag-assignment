"""리랭커 미세조정(run21): KURE-Reranker-nano를 약관에서 만든 학습 질문(eval/train_synth.json)으로 추가 학습한다.
- 양성: 학습 질문의 정답 근거를 담은 후보(대회 판정과 같은 passage_ok: 2-gram 70% + 특약 쪽 범위).
- 음성(어려운 오답): 실제 파이프라인과 같은 1단계(e5-small 위계 임베딩 + 특약 범위 우선) 상위 30개 중 정답이 아닌 것.
  같은 문구인데 다른 특약 쪽 사본은 passage_ok가 거짓이라 자연스럽게 음성으로 들어간다.
- 질문마다 양성 1개 + 음성 NEG개를 한 묶음으로, 양성이 1등이 되도록 softmax 교차엔트로피(listwise)로 학습한다.
- 대회 질문은 쓰지 않는다. 학습 질문은 평가 문항 출처 청크를 빼고 만들었고 평가 질문과 비슷한 것은 버렸다(make_train_synth.py).
사용: python eval/train_reranker.py --out runs/run21/model [--epochs 1] [--neg 7] [--lr 2e-5] [--seed 42]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["EMBED_VARIANT"] = "path"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import path_index  # noqa: E402
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402

BASE = "nlpai-lab/KURE-Reranker-nano"


def build(items, neg, rng):
    """질문마다 (질문, [양성, 음성...]) 묶음을 만든다. 1단계 후보 30개에 양성이 없으면 출처 청크를 양성으로 쓴다."""
    import numpy as np
    ranges = load_clause_ranges()
    path_index._load("path")
    st = path_index._st
    chunks = st["chunks"]
    by_id = {c["id"]: c for c in chunks}
    q_emb = st["model"].encode(["query: " + i["question"] for i in items], normalize_embeddings=True, batch_size=64)
    sims = q_emb @ st["emb"].T
    groups = []
    for it, s in zip(items, sims):
        it = {**it, "page": None}
        order = list(np.argsort(-s, kind="stable"))
        secs = detect_fuzzy(it["question"])
        if secs:
            inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
            order = inside + [i for i in order if i not in set(inside)]
        cands = [{"text": chunks[i]["text"][:500], "page": chunks[i]["page"]} for i in order[:30]]
        pos = [p for p in cands if passage_ok(it, p, ranges)]
        negs = [p for p in cands if not passage_ok(it, p, ranges)]
        if not pos:
            src = by_id.get(it["source_chunk"])
            if not src:
                continue
            pos = [{"text": src["text"][:500], "page": src["page"]}]
        if len(negs) < neg:
            continue
        hard = negs[:neg // 2 + 1]  # 1단계 상위의 가장 헷갈리는 오답
        rest = rng.sample(negs[neg // 2 + 1:], neg - len(hard))
        groups.append((it["question"], [pos[0]["text"]] + [p["text"] for p in hard + rest]))
    return groups


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--neg", type=int, default=7)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=4, help="질문 묶음 수(묶음당 1+neg 쌍)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    items = json.loads((HERE / "train_synth.json").read_text(encoding="utf-8"))
    groups = build(items, a.neg, rng)
    rng.shuffle(groups)
    print(f"학습 묶음 {len(groups)}개 (질문 {len(items)}개 중), 묶음당 쌍 {1 + a.neg}개", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).cuda()
    model.gradient_checkpointing_enable()  # 6GB GPU 메모리 절약
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = (len(groups) // a.batch) * a.epochs // a.accum
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), max(1, steps))
    scaler = torch.amp.GradScaler("cuda")
    t, step = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(groups)
        for b in range(0, len(groups) - a.batch + 1, a.batch):
            batch = groups[b:b + a.batch]
            qs = [q for q, ps in batch for _ in ps]
            ps = [p for _, pl in batch for p in pl]
            enc = tok(qs, ps, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.view(len(batch), -1).float()
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device="cuda")) / a.accum
            scaler.scale(loss).backward()
            if (b // a.batch + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
                step += 1
                if step % 20 == 0:
                    print(f"  epoch {ep + 1} step {step}/{steps} loss {loss.item() * a.accum:.4f} ({time.time() - t:.0f}초)", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_args.json").write_text(json.dumps({**vars(a), "base": BASE, "groups": len(groups)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out} ({time.time() - t:.0f}초)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
