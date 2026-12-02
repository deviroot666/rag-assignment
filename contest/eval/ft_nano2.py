"""KURE-Reranker-nano 미세조정(야간 지시 반영판). 학습 데이터는 기존 eval/train_synth.json(2026-12-01에 Haiku API로 생성)을 그대로 쓴다 → 이 모델에서 나온 제출 파일은 이름에 ft를 붙이고 '규칙 확인 후 제출'로 표시한다.
새 API 호출 없음, 대회 질문 사용 안 함, seed 42. 아래 명령 순서가 재현 절차다.
  python -m eval.ft_nano2 prep [--neg emb|nano]    # 분리 필터 + 학습 묶음 → eval/ft2_groups_<neg>.json
  python -m eval.ft_nano2 train --tag emb|nano     # 1 epoch 미세조정 → runs/ft_nano_<tag>/model (걸린 시간 기록)
  python -m eval.ft_nano2 eval --tag emb|nano      # synth 242문항: 단독 Hit@1, run73에서 nano만 교체했을 때 고침/깸
  python -m eval.ft_nano2 contest --tag emb --run run97ft   # 채택 기준을 넘었을 때만
분리: 평가용 synth 242문항의 출처 청크(S), 그 앞뒤 이웃 청크(N), S와 70% 이상 같은 문구의 청크(D, 다른 특약의 사본)에서 나온 학습 질문을 모두 뺀다.
오답(negative): emb = 기존 코드와 같음(e5-small 위계 임베딩 상위 30개 중 정답이 아닌 것: 앞 4개 + 나머지에서 무작위 3개).
               nano = 같은 상위 30개 중 원래 nano 점수가 높은 오답 7개.
               embc = emb와 같되 오답에서 (가) 정답 쪽 청크의 앞뒤 이웃, (나) 같은 문구의 사본(정답 청크와 70% 이상 같거나 정답 문구를 70% 이상 담은 청크),
                      (다) 채운 본문이 평가에서 정답으로 인정되는 청크를 뺀다. 모자라면 상위 30개 밖에서 순서대로 채운다. (재시도, 2026-12-02)
  python -m eval.ft_nano2 negcheck --tag emb       # 1차 오답 중 (가)(나)(다)가 몇 쌍이었는지 집계
  python -m eval.ft_nano2 prep --neg embc --all    # 분리 필터 없이 학습 질문 전체(제출용 모델) → ft2_groups_embc_all.json
입력 형식은 추론과 같게 '위계 접두어 + 원문 청크 500자'로 한다(기존 train_reranker.py는 접두어가 없었음 — 추론 입력과 맞추려고 고침).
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
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.ft_pipeline import CHUNKS, NANO, SEED, nano_input, run73_with, scorer  # noqa: E402
from eval.judge import bigrams  # noqa: E402

NEG = 7


def excluded_chunks():
    """평가 쪽으로 보고 학습 질문에서 뺄 청크: S(평가 출처), N(이웃), D(같은 문구 사본)."""
    items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
    cid = {c["id"]: i for i, c in enumerate(CHUNKS)}
    S = {cid[it["source_chunk"]] for it in items if it.get("source_chunk") in cid}
    N = {j for i in S for j in (i - 1, i + 1) if 0 <= j < len(CHUNKS)} - S
    bg = [bigrams(clean_ext(c["text"])) for c in CHUNKS]

    def cov(a, b):
        t = sum(a.values())
        return sum(min(c, b[k]) for k, c in a.items()) / t if t else 0.0
    D = {i for i in range(len(CHUNKS)) if i not in S and i not in N and any(cov(bg[i], bg[s]) >= 0.7 or cov(bg[s], bg[i]) >= 0.7 for s in S)}
    return S, N, D, cid

def _cov(a, b):
    t = sum(a.values())
    return sum(min(c, b[k]) for k, c in a.items()) / t if t else 0.0


class NegKind:
    """오답 후보가 빼야 할 종류인지 판정: 가(정답 쪽 청크의 앞뒤 이웃), 나(같은 문구의 사본), 다(채운 본문이 평가에서 정답으로 인정)."""

    def __init__(self):
        from eval.fill import fill
        from eval.judge import coverage
        self.cov_gold = coverage
        self.bg = [bigrams(clean_ext(c["text"])) for c in CHUNKS]
        self.filled = [fill("", {"text": c["text"][:500], "page": c["page"]}, "both", None, "ext")["text"] for c in CHUNKS]
        self.ranges = load_clause_ranges()

    def kinds(self, it, right, i):
        """right = 정답 쪽 청크 번호들(출처 청크 + 정답으로 쓴 청크). 반환: {'가','나','다'}의 부분집합."""
        k = set()
        if any(abs(i - r) == 1 for r in right):
            k.add("가")
        same = any(_cov(self.bg[i], self.bg[r]) >= 0.7 or _cov(self.bg[r], self.bg[i]) >= 0.7 for r in right)
        has_gold = max(self.cov_gold(it["gold_text"], CHUNKS[i]["text"][:500]), self.cov_gold(it["gold_text"], self.filled[i])) >= 0.7
        if "가" not in k and (same or has_gold):
            k.add("나")
        if passage_ok({**it, "page": None}, {"text": self.filled[i], "page": CHUNKS[i]["page"]}, self.ranges):
            k.add("다")
        return k


def cmd_negcheck(tag):
    from eval.ft_pipeline import META
    items = {(it["question"], it["source_chunk"]): it for it in json.loads((HERE / "train_synth.json").read_text(encoding="utf-8"))}
    cid = {c["id"]: i for i, c in enumerate(CHUNKS)}
    groups = json.loads((HERE / f"ft2_groups_{tag}.json").read_text(encoding="utf-8"))
    nk = NegKind()
    cnt = {"가": 0, "나": 0, "나-다른 특약": 0, "나-같은 특약": 0, "나-특약 지정 질문": 0, "다": 0, "가·나·다 중 하나라도": 0}
    g_any = pairs = 0
    for g in groups:
        it = items[(g["q"], g["src"])]
        right = {g["pos"], cid[g["src"]]}
        hit = False
        for i in g["neg"]:
            pairs += 1
            k = nk.kinds(it, right, i)
            for x in k:
                cnt[x] += 1
            if "나" in k:
                other = META[i].get("section") != META[cid[g["src"]]].get("section")
                cnt["나-다른 특약" if other else "나-같은 특약"] += 1
                cnt["나-특약 지정 질문"] += bool(it.get("special_clause"))
            if k:
                cnt["가·나·다 중 하나라도"] += 1
                hit = True
        g_any += hit
    print(f"[{tag}] 학습 묶음 {len(groups)}개, 오답 {pairs}쌍 중: (가) 정답 쪽 청크의 앞뒤 이웃 {cnt['가']}쌍 | (나) 같은 문구의 사본 {cnt['나']}쌍 (다른 특약 {cnt['나-다른 특약']}, 같은 특약 {cnt['나-같은 특약']};"
          f" 그중 특약을 지정한 질문 {cnt['나-특약 지정 질문']}) | (다) 채운 본문이 평가에서 정답으로 인정 {cnt['다']}쌍 | 하나라도 해당 {cnt['가·나·다 중 하나라도']}쌍 ({cnt['가·나·다 중 하나라도'] / pairs:.1%}),"
          f" 그런 오답이 든 묶음 {g_any}개 ({g_any / len(groups):.1%})")
    (HERE / f"ft2_negcheck_{tag}.json").write_text(json.dumps({"groups": len(groups), "pairs": pairs, **cnt, "groups_with_any": g_any}, ensure_ascii=False), encoding="utf-8")


def cmd_prep(neg_mode, use_all=False):
    import numpy as np
    from eval import path_index
    rng = random.Random(SEED)
    items = json.loads((HERE / "train_synth.json").read_text(encoding="utf-8"))
    S, N, D, cid = excluded_chunks()
    reason = {"S": 0, "N": 0, "D": 0, "출처 청크 없음": 0}
    keep = []
    for it in items:
        ci = cid.get(it.get("source_chunk"))
        if ci is None:
            reason["출처 청크 없음"] += 1
        elif ci in S:
            reason["S"] += 1
        elif ci in N:
            reason["N"] += 1
        elif ci in D:
            reason["D"] += 1
        else:
            keep.append(it)
    print(f"학습 질문 {len(items)}개 중 뺀 문항 {len(items) - len(keep)}개: 평가 출처 청크 {reason['S']}, 그 이웃 청크 {reason['N']}, 같은 문구 사본 {reason['D']}, 출처 불명 {reason['출처 청크 없음']}"
          f" → 남은 {len(keep)}개 | 청크 기준: S {len(S)}, N {len(N)}, D {len(D)}, 학습에 쓸 수 있는 청크 {len(CHUNKS) - len(S | N | D)}", flush=True)
    banned = S | N | D
    if use_all:  # 제출용: 분리 필터 없이 출처가 있는 학습 질문 전체
        keep = [it for it in items if cid.get(it.get("source_chunk")) is not None]
        banned = set()
        print(f"--all: 분리 필터를 쓰지 않고 학습 질문 {len(keep)}개 전체를 쓴다", flush=True)
    clean = neg_mode == "embc"
    nk = NegKind() if clean else None
    dropped = {"가": 0, "나": 0, "다": 0}
    extended = 0
    ranges = load_clause_ranges()
    path_index._load("path")
    st = path_index._st
    chunks = st["chunks"]
    assert [c["id"] for c in chunks] == [c["id"] for c in CHUNKS], "청크 순서가 다름"
    sims = st["model"].encode(["query: " + i["question"] for i in keep], normalize_embeddings=True, batch_size=64) @ st["emb"].T
    pre = []
    for it, s in zip(keep, sims):
        it2 = {**it, "page": None}
        order = [int(i) for i in np.argsort(-s, kind="stable")]
        secs = detect_fuzzy(it["question"])
        if secs:
            inside = [i for i in order if any(x["start"] <= chunks[i]["page"] <= x["end"] for x in secs)]
            ins = set(inside)
            order = inside + [i for i in order if i not in ins]
        cands = order[:30]
        ok = [passage_ok(it2, {"text": chunks[i]["text"][:500], "page": chunks[i]["page"]}, ranges) for i in cands]
        # 정답으로 쓸 청크도 평가 쪽(S·N·D)이면 안 된다: 평가 쪽이 아닌 통과 후보, 없으면 출처 청크
        pos = [i for i, o in zip(cands, ok) if o and i not in banned] or ([cid[it["source_chunk"]]])
        negs = [i for i, o in zip(cands, ok) if not o]
        if clean:
            right = {pos[0], cid[it["source_chunk"]]} | {i for i, o in zip(cands, ok) if o}
            kept = []
            for i in negs:
                k = nk.kinds(it, right, i)
                for x in k:
                    dropped[x] += 1
                if not k:
                    kept.append(i)
            if len(kept) < NEG:  # 모자라면 상위 30개 밖에서 순서대로 채운다(같은 기준으로 거름)
                extended += 1
                for i in order[30:120]:
                    if len(kept) >= NEG:
                        break
                    if not passage_ok(it2, {"text": chunks[i]["text"][:500], "page": chunks[i]["page"]}, ranges) and not nk.kinds(it, right, i):
                        kept.append(i)
            negs = kept
        if len(negs) >= NEG:
            pre.append((it, pos[0], negs))
    if neg_mode == "nano":
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(SEED)
        ce = CrossEncoder(NANO, device="cuda", max_length=512)
        pairs = [(it["question"], nano_input(i)) for it, _, negs in pre for i in negs]
        t0 = time.time()
        sc = []
        for b in range(0, len(pairs), 4800):
            sc.extend(float(v) for v in ce.predict(pairs[b:b + 4800], batch_size=16, show_progress_bar=False))
            print(f"  nano 채점 {min(b + 4800, len(pairs))}/{len(pairs)} ({time.time() - t0:.0f}초)", flush=True)
    groups, k = [], 0
    for it, pos, negs in pre:
        if neg_mode == "nano":
            s = sc[k:k + len(negs)]
            k += len(negs)
            chosen = [i for i, _ in sorted(zip(negs, s), key=lambda t: -t[1])[:NEG]]
        else:  # emb, embc
            hard = negs[:NEG // 2 + 1]
            chosen = hard + rng.sample(negs[NEG // 2 + 1:], NEG - len(hard))
        groups.append({"q": it["question"], "pos": pos, "neg": chosen, "src": it["source_chunk"]})
    rng.shuffle(groups)
    name = neg_mode + ("_all" if use_all else "")
    f = HERE / f"ft2_groups_{name}.json"
    f.write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
    if clean:
        print(f"오답 정리: 상위 30개 오답 후보에서 뺀 수 (가) 이웃 {dropped['가']}, (나) 사본 {dropped['나']}, (다) 평가에서 정답 인정 {dropped['다']} (겹쳐 셈) | 30개 밖에서 채운 묶음 {extended}개")
    bad = 0 if use_all else sum(g["pos"] in (S | N | D) for g in groups)
    print(f"학습 묶음 {len(groups)}개 저장 → {f.name} (정답 1 + 오답 {NEG}, 오답 방식 {neg_mode}) | 정답 청크가 평가 쪽인 묶음 {bad}개")


def cmd_train(tag, epochs=1, batch=4, accum=4, lr=2e-5):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    groups = json.loads((HERE / f"ft2_groups_{tag}.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(NANO)
    model = AutoModelForSequenceClassification.from_pretrained(NANO, num_labels=1).cuda()
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = (len(groups) // batch) * epochs // accum
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), max(1, steps))
    scaler = torch.amp.GradScaler("cuda")
    print(f"학습 묶음 {len(groups)}개, epoch {epochs}, 묶음 {batch}개 × 누적 {accum}, lr {lr}, 총 {steps} step", flush=True)
    t, step = time.time(), 0
    for ep in range(epochs):
        rng.shuffle(groups)
        for b in range(0, len(groups) - batch + 1, batch):
            bt = groups[b:b + batch]
            qs = [g["q"] for g in bt for _ in range(1 + NEG)]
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
                if step % 10 == 0:
                    print(f"  epoch {ep + 1} step {step}/{steps} loss {loss.item() * accum:.4f} ({time.time() - t:.0f}초)", flush=True)
    out = CONTEST / "runs" / f"ft_nano_{tag}"
    (out / "model").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "model")
    tok.save_pretrained(out / "model")
    sec = round(time.time() - t)
    (out / "train_config.json").write_text(json.dumps({"base": NANO, "data": "eval/train_synth.json (Haiku API로 2026-12-01 생성) → " + ("분리 필터 없이 전체" if tag.endswith("_all") else "분리 필터 적용"), "groups": len(groups), "neg": tag, "epochs": epochs,
                                                       "batch_groups": batch, "accum": accum, "lr": lr, "seed": SEED, "loss": "listwise softmax(정답 1 + 오답 7)",
                                                       "input": "위계 접두어 + 원문 청크 500자", "train_seconds": sec,
                                                       "명령": f"python -m eval.ft_nano2 prep --neg {tag.replace('_all', '')}{' --all' if tag.endswith('_all') else ''} && python -m eval.ft_nano2 train --tag {tag}"}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"TRAIN DONE {out / 'model'} (학습 {sec}초)", flush=True)


def cmd_eval(tag):
    from eval.build_v2 import K, by_score, load_questions
    from eval.select5 import select5
    out = CONTEST / "runs" / f"ft_nano_{tag}"
    ranges = load_clause_ranges()
    qs = load_questions("synth", "run54")
    cache_f = out / "synth_scores.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    if len(cache) < len(qs):
        chk_fn = scorer(NANO)
        chk = [(q, nano_input(p["ci"]), p["score"]) for _, q, _, rows in qs[:5] for p in rows[:20]]
        got = chk_fn([(a, b) for a, b, _ in chk])
        print(f"채점 함수 검증: 원본 nano 재채점과 저장 점수의 최대 차이 {max(abs(x - s) for x, (_, _, s) in zip(got, chk)):.4f} ({len(chk)}쌍)", flush=True)
        del chk_fn
        import torch
        torch.cuda.empty_cache()
        ft = scorer(str(out / "model"))
        t0 = time.time()
        for n, (key, q, _, rows) in enumerate(qs, 1):
            if key not in cache:
                cache[key] = ft([(q, nano_input(p["ci"])) for p in rows])
            if n % 40 == 0:
                cache_f.write_text(json.dumps(cache), encoding="utf-8")
                print(f"  미세조정 nano 채점 {n}/{len(qs)} ({time.time() - t0:.0f}초)", flush=True)
        cache_f.write_text(json.dumps(cache), encoding="utf-8")
        del ft
        torch.cuda.empty_cache()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731

    def alone(use_ft):
        r = {}
        for key, q, it, rows in qs:
            sc = cache[key] if use_ft else [p["score"] for p in rows]
            top = by_score(q, rows, sc, k=K)
            e1 = min(rows, key=lambda p: p["emb"])
            r[key] = rank(it, select5(q, top, "emb1", emb_top={"text": e1["text"], "page": e1["page"]}))
        return r
    n = len(qs)
    m = lambda r: (sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n)  # noqa: E731
    a0, a1 = alone(False), alone(True)
    print(f"synth {n}문항 | nano 단독(run56 방식): 원본 Hit@1 {m(a0)[0]:.3f} / Hit@5 {m(a0)[1]:.3f} / MRR@5 {m(a0)[2]:.4f} → 미세조정 Hit@1 {m(a1)[0]:.3f} / Hit@5 {m(a1)[1]:.3f} / MRR@5 {m(a1)[2]:.4f}"
          f" | 고침 {sum(a1[k] == 1 and a0[k] != 1 for k in a0)} / 깸 {sum(a0[k] == 1 and a1[k] != 1 for k in a0)}", flush=True)
    old = {k: rank(it, t5) for k, _, it, t5 in run73_with("synth", None)}
    new = {k: rank(it, t5) for k, _, it, t5 in run73_with("synth", lambda key, q, rows: cache[key])}
    fix = sum(new[k] == 1 and old[k] != 1 for k in old)
    brk = sum(old[k] == 1 and new[k] != 1 for k in old)
    adopt = fix >= 2 * brk and fix - brk >= 5
    print(f"run73 방식(기준): Hit@1 {m(old)[0]:.3f} / Hit@5 {m(old)[1]:.3f} / MRR@5 {m(old)[2]:.4f}")
    print(f"run73에서 nano만 미세조정으로 교체: Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}"
          f" → {'채택 기준 충족(고침 ≥ 2×깸, 순증 ≥ 5)' if adopt else '기각'}")
    (out / "eval_result.json").write_text(json.dumps({"n": n, "alone_base": m(a0), "alone_ft": m(a1), "run73": m(old), "run73_ft": m(new), "fix": fix, "break": brk,
                                                      "adopt": bool(adopt), "not_worse": m(new)[2] >= m(old)[2] - 1e-9}, ensure_ascii=False), encoding="utf-8")


def cmd_contest(tag, run):
    from eval.make_run01 import check_format
    out_dir = CONTEST / "runs" / f"ft_nano_{tag}"
    ft = scorer(str(out_dir / "model"))
    store_f = out_dir / "contest_scores.json"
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
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run73", "변경": f"nano를 미세조정 모델(runs/ft_nano_{tag}/model)로 교체", "주의": "학습 데이터가 Haiku API로 만든 train_synth.json — 규칙 확인 후 제출",
                                               "명령": f"python -m eval.ft_nano2 contest --tag {tag} --run {run}", "seed": SEED}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "eval", "contest", "negcheck"])
    ap.add_argument("--neg", default="emb", choices=["emb", "nano", "embc"])
    ap.add_argument("--tag", default="emb", choices=["emb", "nano", "embc", "embc_all"])
    ap.add_argument("--all", action="store_true", help="분리 필터 없이 학습 질문 전체(제출용)")
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.cmd == "negcheck":
        cmd_negcheck(a.tag)
    elif a.cmd == "prep":
        cmd_prep(a.neg, a.all)
    elif a.cmd == "train":
        cmd_train(a.tag)
    elif a.cmd == "eval":
        cmd_eval(a.tag)
    else:
        cmd_contest(a.tag, a.run)


if __name__ == "__main__":
    main()
