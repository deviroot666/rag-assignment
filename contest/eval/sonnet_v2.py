"""run36: Sonnet 재순위 v2 (설계 DESIGN_mrr988.md 3단계).
- 후보: runs/<src>/rerank_cache.json(gen_cands.py, N=100 KURE 점수) → 특약 제한 후 상위 K개(기본 20), 위계 접두어를 붙여 보여줌
- 호출마다 후보 순서를 섞고(첫 호출은 원래 순서) 1~5위 번호 + 정답 문장 인용구(후보에서 글자 그대로)를 JSON으로 받는다
- 변형 채점: kure(KURE 순서) / llm(첫 호출 순위) / snap(첫 호출 + 인용구 스냅) / vote(Borda 합) / vote+snap
  스냅: 현재 1등의 인용구 포함률보다 MARGIN 이상 높은 후보가 순위 상위 5개 안에 있으면 그 후보를 1등으로 올린다(대회 판정과 같은 coverage 사용)
- 호출 결과 캐시: runs/<run>/llm_rank.json (모델|K|투표번호|질문). 자체 평가셋 질문만 호출한다.
사용: python eval/sonnet_v2.py --src run35 --run run36 --model claude-sonnet-5-5 --k 20 --votes 1
"""
import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

# 프롬프트는 모든 호출에서 동일하게 유지한다.
SYSTEM = """너는 한국 보험약관 검색 결과 심사관이다.
질문과 번호가 붙은 약관 구절 후보가 주어진다. 각 후보 첫 줄의 [ ]는 그 구절이 속한 특약 > 관 > 조 위치다.
질문에 가장 직접적으로 답이 되는 구절부터 순서대로 번호를 고르고, 가장 좋은 후보에서 답이 되는 문장을 글자 그대로 인용한다.

규칙:
1. 질문이 묻는 내용(정의, 절차, 지급·면책 조건, 금액 등)이 그대로 적힌 구절을 앞에 둔다. 주제만 비슷한 구절은 뒤에 둔다.
2. 질문에 특약 이름이 있으면 그 특약의 구절을 우선한다. 특약 이름이 없으면 보통약관 구절을 우선한다.
3. 같은 조문이 여러 특약에 반복되어 있으면 질문에 맞는 위치의 것을 앞에 둔다.
4. 질문에 없는 사실을 추측하지 않는다. 후보 안에서만 고른다.
5. 인용구는 1위 후보 본문에서 질문에 답이 되는 한두 문장을 한 글자도 바꾸지 말고 그대로 옮긴다(150자 이내, 위계 접두어 제외).
6. 출력은 JSON 한 줄만: {"ranking": [번호, 번호, 번호, 번호, 번호], "quote": "인용구"} (가장 좋은 것부터 5개)."""


def ask(client, model, q, texts, mt=4000, nothink=False):
    body = f"질문: {q}\n\n" + "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    for attempt in range(4):
        try:
            kw = {"thinking": {"type": "between_tools"}} if nothink else {}
            r = client.messages.create(model=model, max_tokens=mt, system=SYSTEM, messages=[{"role": "user", "content": body}], **kw)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    return parse(r), r.usage.input_tokens, r.usage.output_tokens


def parse(r):
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group()) if m else {}
    except Exception:
        d = {}
    rank = [int(x) for x in d.get("ranking", []) if str(x).isdigit()]
    quote = str(d.get("quote", ""))
    if not rank:
        mr = re.search(r'"ranking"\s*:\s*\[([\d,\s]*)\]', text)
        rank = [int(x) for x in re.findall(r"\d+", mr.group(1))][:5] if mr else []
    if not quote:
        mq = re.search(r'"quote"\s*:\s*"(.*)"\s*\}?\s*$', text, re.S)
        quote = mq.group(1) if mq else ""
    return {"ranking": rank, "quote": quote, "stop": getattr(r, "stop_reason", "")}


def body_of(q, texts):
    return f"질문: {q}" + chr(10) * 2 + (chr(10) * 2).join(f"[{i}] {t}" for i, t in enumerate(texts, 1))


def run_batch(client, model, jobs, out, mt=4000, nothink=False):
    """Message Batches API(50% 할인, 보통 수 분~1시간): 요청을 한 번에 올리고 끝날 때까지 기다린다. 배치 id를 저장해 중단돼도 이어 받는다."""
    idf = out / "batch_id.json"
    saved = json.loads(idf.read_text(encoding="utf-8")) if idf.exists() else {}
    sig = len(jobs)
    if saved.get("n") == sig and saved.get("model") == model:
        bid = saved["id"]
        print("기존 배치 이어받기:", bid, flush=True)
    else:
        reqs = [{"custom_id": f"j{i}", "params": {"model": model, "max_tokens": mt, "system": SYSTEM,
                 "messages": [{"role": "user", "content": body_of(q, texts)}], **({"thinking": {"type": "between_tools"}} if nothink else {})}} for i, (_, q, texts) in enumerate(jobs)]
        bid = client.messages.batches.create(requests=reqs).id
        idf.write_text(json.dumps({"id": bid, "n": sig, "model": model}), encoding="utf-8")
        print("배치 제출:", bid, f"({sig}건)", flush=True)
    while True:
        b = client.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"  처리 중 {c.processing} / 완료 {c.succeeded} / 실패 {c.errored}", flush=True)
        time.sleep(20)
    res, i_tok, o_tok = {}, 0, 0
    for r in client.messages.batches.results(bid):
        if r.result.type == "succeeded":
            res[r.custom_id] = parse(r.result.message)
            i_tok += r.result.message.usage.input_tokens
            o_tok += r.result.message.usage.output_tokens
    return res, i_tok, o_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run35")
    ap.add_argument("--run", default="run36")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--votes", type=int, default=1)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4000, dest="mt")
    ap.add_argument("--nothink", action="store_true", help="확장 사고 끄기(출력 토큰 절약)")
    ap.add_argument("--batch", action="store_true", help="Batches API 사용(50%% 할인, 세트별로 제출·대기)")
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    a = ap.parse_args()
    tag = a.model + ("-nothink" if a.nothink else "")
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cache_f = out / "llm_rank.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    data = json.loads((CONTEST / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    ranges = load_clause_ranges()
    use = {"input": 0, "output": 0}
    total = {}
    for name in a.sets:
        items = json.loads((HERE / SETS[name]).read_text(encoding="utf-8"))
        prep, jobs = [], []
        for it, rows in zip(items, data[name]):
            q = it["question"]
            ci_of = {(p["text"], p["page"]): p["ci"] for p in rows}
            top = rerank_filtered(q, rows, len(rows), k=a.k, detector=detect_fuzzy)
            texts = [_prefix(meta[ci_of[(p["text"], p["page"])]], "path") + p["text"] for p in top]
            perms = []
            for v in range(a.votes):
                perm = list(range(len(top)))
                if v:
                    random.Random(f"{q}|{v}").shuffle(perm)
                perms.append(perm)
                key = f"{tag}|k{a.k}|v{v}|{q}"
                if key not in cache:
                    jobs.append((key, q, [texts[j] for j in perm]))
            prep.append((it, top, texts, perms))
        t0 = time.time()
        if a.batch and jobs:
            res, i, o = run_batch(client, a.model, jobs, out, a.mt, a.nothink)
            for n_, (key, _, _) in enumerate(jobs):
                if f"j{n_}" in res:
                    cache[key] = res[f"j{n_}"]
            use["input"] += i
            use["output"] += o
            (out / "batch_id.json").unlink(missing_ok=True)
            jobs_left = [j for j in jobs if j[0] not in cache]
            if jobs_left:
                print("배치 실패 건 직접 재호출:", len(jobs_left), flush=True)
                jobs = jobs_left
            else:
                jobs = []
        with ThreadPoolExecutor(a.workers) as ex:
            for (key, _, _), (res, i, o) in zip(jobs, ex.map(lambda j: ask(client, a.model, j[1], j[2], a.mt, a.nothink), jobs)):
                cache[key] = res
                use["input"] += i
                use["output"] += o
        cache_f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        variants = {}
        for it, top, texts, perms in prep:
            n = len(top)
            res = [cache[f"{tag}|k{a.k}|v{v}|{it['question']}"] for v in range(a.votes)]
            orders = []  # 투표별 원래 후보 번호 순위(상위 5)
            for perm, r in zip(perms, res):
                seen = [perm[x - 1] for x in dict.fromkeys(r["ranking"]) if 1 <= x <= n][:5]
                orders.append(seen)
            first = orders[0] + [j for j in range(n) if j not in orders[0]]
            pts = {j: 0 for j in range(n)}
            for od in orders:
                for r, j in enumerate(od):
                    pts[j] += 5 - r
            vote = sorted(range(n), key=lambda j: (-pts[j], j))
            quotes = [r["quote"] for r in res if r["quote"].strip()]

            def snap(order, margin):
                if not quotes:
                    return order
                cov = {j: sum(coverage(qt, top[j]["text"]) for qt in quotes) / len(quotes) for j in order[:5]}
                best = max(order[:5], key=lambda j: (cov[j], -order.index(j)))
                if cov[best] - cov[order[0]] >= margin and best != order[0]:
                    return [best] + [j for j in order if j != best]
                return order
            cand = {"kure": list(range(n)), "llm": first, "vote": vote}
            for mg in a.margins:
                cand[f"snap{mg}"] = snap(first, mg)
                if a.votes > 1:
                    cand[f"vote+snap{mg}"] = snap(vote, mg)
            for k, od in cand.items():
                variants.setdefault(k, []).append([top[j] for j in od[:5]])
        line = [f"{name}({len(jobs)}회, {time.time() - t0:.0f}초)"]
        for k, ret in variants.items():
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            line.append(f"{k} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}")
            s = total.setdefault(k, [0.0, 0])
            s[0] += m["MRR@5"] * len(items)
            s[1] += len(items)
        print(" | ".join(line), flush=True)
    print("가중 평균 MRR@5:", " | ".join(f"{k} {s[0] / s[1]:.4f}" for k, s in total.items()))
    print(f"이번 호출 토큰 입력 {use['input']} 출력 {use['output']}")


if __name__ == "__main__":
    main()

