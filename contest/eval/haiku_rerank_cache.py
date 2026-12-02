"""run32: Haiku 5.5 재순위(상위 10개 후보 → 1~5위 선택). 후보는 run20 재순위 캐시(bge-m3 N=50 + KURE + 위계 접두어, 특약 이름 제한)의 상위 10개다.
- 프롬프트에는 질문과 후보(위계 접두어 + 본문)만 넣는다. 정답 정보 없음. 모델은 Haiku 5.5만 사용한다.
- 변형: base(KURE 순서) / haiku(Haiku 순서, 못 채운 자리는 KURE 순서) / fuse(KURE 순위와 Haiku 순위의 합, 낮을수록 위)
- 결과 캐시: runs/run32/llm_rank.json (질문+후보 순서별), 다시 실행하면 저장된 호출은 건너뛴다.
사용: python eval/haiku_rerank_cache.py [--src run20] [--sets 바텀업 탑다운 ...] [--top 10]
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

MODEL = "claude-haiku-5-5"  # --model로 바꿀 수 있음(자체 평가셋 비교용)

# 프롬프트는 모든 호출에서 동일하게 유지한다.
SYSTEM = """너는 한국 보험약관 검색 결과 심사관이다.
질문과 번호가 붙은 약관 구절 후보가 주어진다. 각 후보 첫 줄의 [ ]는 그 구절이 속한 특약 > 관 > 조 위치다.
질문에 가장 직접적으로 답이 되는 구절부터 순서대로 번호를 고른다.

규칙:
1. 질문이 묻는 내용(정의, 절차, 지급·면책 조건, 금액 등)이 그대로 적힌 구절을 앞에 둔다. 주제만 비슷한 구절은 뒤에 둔다.
2. 질문에 특약 이름이 있으면 그 특약의 구절을 우선한다. 특약 이름이 없으면 보통약관 구절을 우선한다.
3. 같은 조문이 여러 특약에 반복되어 있으면 질문에 맞는 위치의 것을 앞에 둔다.
4. 질문에 없는 사실을 추측하지 않는다. 후보 안에서만 고른다.
5. 출력은 JSON 한 줄만: {"ranking": [번호, 번호, 번호, 번호, 번호]} (가장 좋은 것부터 5개)."""


def load_prefix_map():
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    return {(c["text"][:500], c["page"]): _prefix(m, "path") for c, m in zip(chunks, meta)}


def ask(client, q, texts, model=MODEL):
    body = f"질문: {q}\n\n" + "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    for attempt in range(4):
        try:
            r = client.messages.create(model=model, max_tokens=300, system=SYSTEM, messages=[{"role": "user", "content": body}])
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\[[\d,\s]*\]", text)
    rank = [int(x) for x in re.findall(r"\d+", m.group())] if m else []
    return rank, r.usage.input_tokens, r.usage.output_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run20")
    ap.add_argument("--run", default="run32")
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cache_f = out / "llm_rank.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    data = json.loads((CONTEST / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    pmap = load_prefix_map()
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    ranges = load_clause_ranges()
    use = {"input": 0, "output": 0}
    for name in a.sets:
        items = json.loads((HERE / SETS[name]).read_text(encoding="utf-8"))
        tops, jobs = [], []
        for it, rows in zip(items, data[name]):
            q = it["question"]
            top = rerank_filtered(q, rows, len(rows), k=a.top, detector=detect_fuzzy)
            texts = [pmap.get((p["text"], p["page"]), "") + p["text"] for p in top]
            tops.append((top, texts))
            if f"{a.top}|{q}" not in cache:
                jobs.append((q, texts))
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for (q, _), (rank, i, o) in zip(jobs, ex.map(lambda j: ask(client, j[0], j[1], a.model), jobs)):
                cache[f"{a.top}|{q}"] = rank
                use["input"] += i
                use["output"] += o
        cache_f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        res = {"base": [], "haiku": [], "fuse": []}
        for it, (top, texts) in zip(items, tops):
            n = len(top)
            hr = [x - 1 for x in dict.fromkeys(cache[f"{a.top}|{it['question']}"]) if 1 <= x <= n][:5]
            haiku = hr + [j for j in range(n) if j not in hr]
            hpos = {j: r for r, j in enumerate(haiku)}
            fuse = sorted(range(n), key=lambda j: (j + hpos[j], j))
            res["base"].append(top[:5])
            res["haiku"].append([top[j] for j in haiku[:5]])
            res["fuse"].append([top[j] for j in fuse[:5]])
        line = [f"{name}(호출 {len(jobs)}회, {time.time() - t0:.0f}초)"]
        for label, ret in res.items():
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            line.append(f"{label} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)
    cost = use["input"] * 0.10 / 1e6 + use["output"] * 0.50 / 1e6
    print(f"이번 호출 토큰 입력 {use['input']} 출력 {use['output']} → 약 ${cost:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
