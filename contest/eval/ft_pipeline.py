"""4단계 실행: KURE-Reranker-nano 미세조정(로컬 전용, 유료 API 없음, 대회 질문 사용 안 함, seed 42). 단계별 명령이 그대로 재현 절차다.
  python -m eval.ft_pipeline split     # 청크 8:2 분리(연속 8청크 블록 단위) → eval/ft_split.json
  python -m eval.ft_pipeline gen       # 로컬 LLM(Qwen/Qwen3-1.7B)으로 학습 쪽 청크마다 질문 생성 → eval/ft_questions.jsonl
  python -m eval.ft_pipeline mine      # 질문마다 nano 재순위 상위의 오답 청크를 hard negative로 → eval/ft_groups.json
  python -m eval.ft_pipeline train     # KURE-nano 미세조정 → runs/ft_nano/model
  python -m eval.ft_pipeline eval      # 보류(평가 쪽) synth 문항에서 기준(run73 방식) 대비 고침/깸
  python -m eval.ft_pipeline contest --run run97   # (채택됐을 때만) 대회 질문 재순위 → 제출 파일
분리 원칙: 평가 쪽 청크, 그 앞뒤 이웃 청크, 평가 쪽 청크와 70% 이상 같은 문구의 청크(다른 특약의 사본)는 학습 질문·오답 후보 어디에도 쓰지 않는다.
평가는 기존 synth(기호 제거 정답) 중 정답 출처 청크가 평가 쪽인 문항으로만 한다.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import _load, clean_ext  # noqa: E402
from eval.judge import bigrams, coverage, normalize  # noqa: E402
from eval.path_index import _prefix  # noqa: E402

SEED = 42
NANO = "nlpai-lab/KURE-Reranker-nano"
LLM = "Qwen/Qwen3-1.7B"
FT = CONTEST / "runs" / "ft_nano"
SPLIT, QFILE, GFILE = HERE / "ft_split.json", HERE / "ft_questions.jsonl", HERE / "ft_groups.json"
CHUNKS, POS = _load()
META = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
BLOCK = 8


def nano_input(ci):
    return _prefix(META[ci], "path") + CHUNKS[ci]["text"][:500]


def cmd_split():
    n = len(CHUNKS)
    blocks = sorted({i // BLOCK for i in range(n)})
    rng = random.Random(SEED)
    rng.shuffle(blocks)
    tb = set(blocks[:round(len(blocks) * 0.2)])
    test = [i for i in range(n) if i // BLOCK in tb]
    ts = set(test)
    bg = [bigrams(clean_ext(c["text"])) for c in CHUNKS]

    def cov(a, b):
        t = sum(a.values())
        return sum(min(c, b[k]) for k, c in a.items()) / t if t else 0.0
    adj = sorted(i for i in range(n) if i not in ts and ((i - 1) in ts or (i + 1) in ts))
    dup = sorted(i for i in range(n) if i not in ts and i not in adj and any(cov(bg[i], bg[t]) >= 0.7 or cov(bg[t], bg[i]) >= 0.7 for t in test))
    train = [i for i in range(n) if i not in ts and i not in set(adj) and i not in set(dup)]
    items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
    cid = {c["id"]: i for i, c in enumerate(CHUNKS)}
    ev = [it["qid"] for it in items if cid.get(it.get("source_chunk")) in ts]
    SPLIT.write_text(json.dumps({"seed": SEED, "block": BLOCK, "test": test, "train": train, "dropped_adjacent": adj, "dropped_duplicate": dup, "eval_qids": ev}, ensure_ascii=False), encoding="utf-8")
    print(f"청크 {n}개 → 평가 쪽 {len(test)} ({len(test) / n:.1%}), 학습 쪽 {len(train)}, 학습에서 뺀 청크: 평가 쪽 이웃 {len(adj)}, 평가 쪽과 같은 문구 {len(dup)}")
    print(f"평가 문항(synth 중 정답 출처 청크가 평가 쪽): {len(ev)}/{len(items)}")


SYS = "너는 보험 약관 구절을 읽고, 보험 가입자가 실제로 물어볼 만한 질문을 만드는 도우미다."
USER = """아래는 보험 약관의 한 구절이다.

위치: {path}
구절:
{text}

이 구절만 읽고 답할 수 있는 질문 3개를 만들어라.
1번은 일상 말투의 질문, 2번은 핵심 단어만 늘어놓은 검색어, 3번은 자기 상황을 설명하며 묻는 질문으로 한다.
질문마다 답의 근거가 되는 문장 하나를 구절에서 글자 하나 바꾸지 말고 그대로 복사한다.
출력은 JSON 배열 한 개만 쓴다: [{{"q": "질문", "evidence": "근거 문장"}}, {{"q": "...", "evidence": "..."}}, {{"q": "...", "evidence": "..."}}]"""


def parse_qa(text):
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            d = json.loads(m.group())
            return [(str(x.get("q", "")), str(x.get("evidence", ""))) for x in d if isinstance(x, dict)]
        except Exception:
            pass
    return [(a, b) for a, b in re.findall(r'"q"\s*:\s*"(.*?)"\s*,\s*"evidence"\s*:\s*"(.*?)"\s*\}', text, re.S)]


def cmd_gen(batch=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    done = set()
    if QFILE.exists():
        for line in QFILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["ci"])
    todo = [i for i in sp["train"] if i not in done and len(normalize(clean_ext(CHUNKS[i]["text"]))) >= 60]
    print(f"질문을 만들 청크 {len(todo)}개 (이미 한 것 {len(done)})", flush=True)
    if not todo:
        return
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(LLM, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.float16).cuda().eval()
    synth_q = [set(bigrams(it["question"])) for it in json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))]
    t0, kept, made = time.time(), 0, 0
    with open(QFILE, "a", encoding="utf-8") as w:
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            prompts = []
            for i in part:
                path = _prefix(META[i], "path").strip() or "(위치 정보 없음)"
                msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": USER.format(path=path, text=clean_ext(CHUNKS[i]["text"]).strip())}]
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=420, do_sample=False, repetition_penalty=1.05, pad_token_id=tok.pad_token_id)
            for i, o in zip(part, out):
                text = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                nchunk = normalize(clean_ext(CHUNKS[i]["text"]))
                good, seen = [], set()
                for q, ev in parse_qa(text):
                    made += 1
                    q, ev = q.strip(), ev.strip()
                    nev = normalize(ev)
                    if not (6 <= len(q) <= 160) or len(nev) < 12 or not re.search(r"[가-힣]", q):
                        continue
                    if nev not in nchunk and coverage(ev, clean_ext(CHUNKS[i]["text"])) < 0.9:
                        continue  # 근거가 구절에 그대로 없으면 버린다
                    if coverage(ev, q) >= 0.8 or q in seen:
                        continue  # 근거를 그대로 베낀 질문, 중복 질문
                    qb = set(bigrams(q))
                    if any(len(qb & s) / max(1, len(qb | s)) >= 0.5 for s in synth_q):
                        continue  # 평가 질문과 너무 비슷하면 버린다(누수 방지)
                    seen.add(q)
                    good.append({"q": q, "evidence": ev})
                kept += len(good)
                w.write(json.dumps({"ci": i, "chunk": CHUNKS[i]["id"], "qa": good}, ensure_ascii=False) + "\n")
            w.flush()
            n = min(b + batch, len(todo))
            if (b // batch) % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} 청크, 만든 질문 {made} 중 통과 {kept} ({el:.0f}초, 남은 예상 {el / n * (len(todo) - n) / 60:.0f}분)", flush=True)
    print("GEN DONE", flush=True)


def load_questions():
    out = []
    for line in QFILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            for k, qa in enumerate(d["qa"]):
                out.append({"id": f"ft{d['ci']:04d}_{k}", "ci": d["ci"], "q": qa["q"], "evidence": qa["evidence"]})
    return out


def cmd_mine(neg=7, topn=30):
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.manual_seed(SEED)
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    banned = set(sp["test"]) | set(sp["dropped_adjacent"]) | set(sp["dropped_duplicate"])
    Q = load_questions()
    print(f"학습 질문 {len(Q)}개", flush=True)
    em = SentenceTransformer("BAAI/bge-m3", device="cuda")
    em.max_seq_length = 512
    emb = em.encode([c["text"] for c in CHUNKS], normalize_embeddings=True, batch_size=16)
    sims = em.encode([x["q"] for x in Q], normalize_embeddings=True, batch_size=32) @ emb.T
    del em
    torch.cuda.empty_cache()
    cands = []
    for x, s in zip(Q, sims):
        top = [int(i) for i in np.argsort(-s, kind="stable")[:topn]]
        cands.append(top + ([x["ci"]] if x["ci"] not in top else []))
    ce = CrossEncoder(NANO, device="cuda", max_length=512)
    pairs = [(x["q"], nano_input(i)) for x, cl in zip(Q, cands) for i in cl]
    t0 = time.time()
    sc = []
    for b in range(0, len(pairs), 4800):
        sc.extend(float(v) for v in ce.predict(pairs[b:b + 4800], batch_size=16, show_progress_bar=False))
        print(f"  nano 채점 {min(b + 4800, len(pairs))}/{len(pairs)} ({time.time() - t0:.0f}초)", flush=True)
    clean = {}
    groups, k, top1 = [], 0, 0
    for x, cl in zip(Q, cands):
        s = sc[k:k + len(cl)]
        k += len(cl)
        order = sorted(zip(cl, s), key=lambda t: -t[1])
        top1 += order[0][0] == x["ci"]
        negs = []
        for i, _ in order:
            if i == x["ci"] or i in banned:
                continue
            if i not in clean:
                clean[i] = clean_ext(CHUNKS[i]["text"])
            if coverage(x["evidence"], clean[i]) >= 0.7:
                continue  # 근거 문장을 담은 다른 청크(이웃·사본)는 오답으로 쓰지 않는다
            negs.append(i)
            if len(negs) == neg:
                break
        if len(negs) == neg:
            groups.append({"id": x["id"], "q": x["q"], "pos": x["ci"], "neg": negs})
    GFILE.write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
    print(f"학습 묶음 {len(groups)}개 저장 (정답 1 + 오답 {neg}) | 원래 nano가 정답 청크를 후보 중 1위로 둔 비율 {top1 / len(Q):.3f}")


def cmd_train(epochs=2, batch=4, accum=2, lr=2e-5):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    groups = json.loads(GFILE.read_text(encoding="utf-8"))
    rng.shuffle(groups)
    tok = AutoTokenizer.from_pretrained(NANO)
    model = AutoModelForSequenceClassification.from_pretrained(NANO, num_labels=1).cuda()
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = (len(groups) // batch) * epochs // accum
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), max(1, steps))
    scaler = torch.amp.GradScaler("cuda")
    print(f"학습 묶음 {len(groups)}개, epoch {epochs}, 묶음 {batch}개×누적 {accum}, lr {lr}, 총 {steps} step", flush=True)
    t, step = time.time(), 0
    for ep in range(epochs):
        rng.shuffle(groups)
        for b in range(0, len(groups) - batch + 1, batch):
            bt = groups[b:b + batch]
            qs = [g["q"] for g in bt for _ in range(1 + len(g["neg"]))]
            ps = [nano_input(i) for g in bt for i in [g["pos"]] + g["neg"]]
            enc = tok(qs, ps, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.view(len(bt), -1).float()
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(bt), dtype=torch.long, device="cuda")) / accum
            scaler.scale(loss).backward()
            if (b // batch + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
                step += 1
                if step % 20 == 0:
                    el = time.time() - t
                    print(f"  epoch {ep + 1} step {step}/{steps} loss {loss.item() * accum:.4f} ({el:.0f}초, 남은 예상 {el / step * (steps - step) / 60:.0f}분)", flush=True)
    out = FT / "model"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (FT / "train_config.json").write_text(json.dumps({"base": NANO, "epochs": epochs, "batch_groups": batch, "accum": accum, "lr": lr, "seed": SEED, "groups": len(groups),
                                                      "loss": "listwise softmax(정답 1 + 오답 7)", "input": "위계 접두어 + 원문 청크 500자", "llm": LLM,
                                                      "seconds": round(time.time() - t)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"TRAIN DONE 저장: {out} ({time.time() - t:.0f}초)", flush=True)


def scorer(path):
    """미세조정 모델(또는 원본)의 로짓 채점 함수. CrossEncoder와 같은 쌍 인코딩(질문, 본문), 최대 512토큰."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1).cuda().eval()

    def score(pairs, bs=16):
        out = [0.0] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][1]))
        with torch.inference_mode():
            for b in range(0, len(order), bs):
                idx = order[b:b + bs]
                enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
                for i, v in zip(idx, model(**enc).logits.view(-1).float().cpu().tolist()):
                    out[i] = v
        return out
    return score


def run73_with(split, score_of_rows, keys=None):
    """기준(run73 방식)에서 nano 점수만 score_of_rows(key, q, rows)로 바꿔 5칸을 만든다. score_of_rows가 None이면 원래 점수."""
    from eval.build_v2 import K, arrange_c, by_score, load_questions
    from eval.select5 import select5
    from eval.v3_judge import aux73
    aux = aux73(split)
    prep = []
    for key, q, it, rows in load_questions(split, "run54"):
        if keys is not None and key not in keys:
            continue
        if score_of_rows is not None:
            new = score_of_rows(key, q, rows)
            rows = [{**p, "score": s} for p, s in zip(rows, new)]
        prep.append((key, q, it, rows, by_score(q, rows, [p["score"] for p in rows], k=K)))
    aux.ensure("base", [(key, q, p["ci"]) for key, q, _, _, top in prep for p in top])
    out = []
    for key, q, it, rows, top in prep:
        order = arrange_c(q, top, [aux.get("base", key, p["ci"]) for p in top])
        e1 = min(rows, key=lambda p: p["emb"])
        out.append((key, q, it, select5(q, order, "emb1", emb_top={"text": e1["text"], "page": e1["page"]})))
    return out


def cmd_eval():
    from eval.build_v2 import load_questions
    from eval.evaluate import load_clause_ranges, passage_ok
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    keys = set(sp["eval_qids"])
    ranges = load_clause_ranges()
    # 원본 nano를 같은 방식으로 채점해 저장된 점수와 같은지 확인(채점 함수 검증)
    base_fn = scorer(NANO)
    qs = [x for x in load_questions("synth", "run54") if x[0] in keys]
    chk = [(q, nano_input(p["ci"]), p["score"]) for _, q, _, rows in qs[:5] for p in rows[:20]]
    got = base_fn([(a, b) for a, b, _ in chk])
    print(f"채점 함수 검증: 원본 nano 재채점과 저장 점수의 최대 차이 {max(abs(x - s) for x, (_, _, s) in zip(got, chk)):.4f} ({len(chk)}쌍)", flush=True)
    del base_fn
    import torch
    torch.cuda.empty_cache()
    ft = scorer(str(FT / "model"))
    cache = {}

    def rescore(key, q, rows):
        cache[key] = ft([(q, nano_input(p["ci"])) for p in rows])
        return cache[key]
    t0 = time.time()
    new = run73_with("synth", rescore, keys)
    old = run73_with("synth", None, keys)
    (FT / "synth_eval_scores.json").write_text(json.dumps(cache), encoding="utf-8")
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    ro = {k: rank(it, t5) for k, _, it, t5 in old}
    rn = {k: rank(it, t5) for k, _, it, t5 in new}
    n = len(ro)
    m = lambda r: (sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n)  # noqa: E731
    fix = sum(rn[k] == 1 and ro[k] != 1 for k in ro)
    brk = sum(ro[k] == 1 and rn[k] != 1 for k in ro)
    mo, mn = m(ro), m(rn)
    adopt = fix >= 2 * brk and fix > 0
    print(f"평가 문항 {n}개 (정답 출처 청크가 평가 쪽인 synth, {time.time() - t0:.0f}초)")
    print(f"기준(run73 방식): Hit@1 {mo[0]:.3f} / Hit@5 {mo[1]:.3f} / MRR@5 {mo[2]:.4f}")
    print(f"nano → 미세조정:  Hit@1 {mn[0]:.3f} / Hit@5 {mn[1]:.3f} / MRR@5 {mn[2]:.4f} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} → {'채택 기준 충족' if adopt else '기각'}")
    (FT / "eval_result.json").write_text(json.dumps({"n": n, "base": mo, "ft": mn, "fix": fix, "break": brk, "adopt": bool(adopt)}, ensure_ascii=False), encoding="utf-8")


def cmd_contest(run):
    from eval.make_run01 import check_format
    ft = scorer(str(FT / "model"))
    store_f = FT / "contest_scores.json"
    store = json.loads(store_f.read_text(encoding="utf-8")) if store_f.exists() else {}
    t0 = time.time()

    def rescore(key, q, rows):
        if key not in store:
            store[key] = ft([(q, nano_input(p["ci"])) for p in rows])
            if len(store) % 10 == 0:
                store_f.write_text(json.dumps(store), encoding="utf-8")
                print(f"  {len(store)}/250 ({time.time() - t0:.0f}초)", flush=True)
        return store[key]
    res = run73_with("contest", rescore)
    store_f.write_text(json.dumps(store), encoding="utf-8")
    out = [{"id": k, "question": q, "contexts": [p["text"][:500] for p in t5]} for k, q, _, t5 in res]
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    r73 = json.loads((CONTEST / "runs/run73/submission_run73.json").read_text(encoding="utf-8"))["results"]
    print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run73 대비 1위가 달라진 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r73))}/250,"
          f" 5칸이 달라진 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r73))}/250")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run73", "변경": "nano를 미세조정 모델(runs/ft_nano/model)로 교체", "명령": "python -m eval.ft_pipeline contest --run " + run,
                                               "seed": SEED, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "gen", "mine", "train", "eval", "contest"])
    ap.add_argument("--run")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "split":
        cmd_split()
    elif a.cmd == "gen":
        cmd_gen()
    elif a.cmd == "mine":
        cmd_mine()
    elif a.cmd == "train":
        cmd_train(epochs=a.epochs)
    elif a.cmd == "eval":
        cmd_eval()
    else:
        cmd_contest(a.run)


if __name__ == "__main__":
    main()
