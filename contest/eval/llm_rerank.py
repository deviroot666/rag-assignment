"""run12: Haiku 5.5 재순위. cross-encoder(run11 pair_cache) 상위 N개를 LLM이 한 번에 보고 가장 직접 답이 되는 순서로 Top-5를 고른다.
- 입력: runs/run11/pair_cache.json(질문 -> {본문: [원문 점수, 재작성 점수]}), runs/run11/rewrites.json
- 프롬프트에는 질문과 후보 본문만 넣는다(정답·평가 정보 없음). 모델은 Haiku 5.5만 사용한다.
- 결과 캐시: runs/run12/llm_rank.json(질문 + 후보 순서별 -> 선택 번호), 다시 실행하면 저장된 것은 호출하지 않는다.
사용: python eval/llm_rerank.py --sets 탑다운2 [--top 10] [--base sum|rw|orig]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.evaluate import evaluate, load_clause_ranges, load_text_to_page, normalize_retrieved  # noqa: E402

MODEL = "claude-haiku-5-5"
SETS = {"탑다운2": "eval_set_topdown2.json", "탑다운": "eval_set_topdown.json", "바텀업": "eval_set.json", "홀드아웃": "eval_set_holdout.json"}
KEYF = {"orig": lambda s: s[0], "rw": lambda s: s[1], "sum": lambda s: s[0] + s[1]}

# 프롬프트는 모든 호출에서 동일하게 유지한다.
SYSTEM = """너는 한국 보험약관 검색 결과 심사관이다.
질문과 번호가 붙은 약관 구절 후보가 주어진다. 질문에 가장 직접적으로 답이 되는 구절부터 순서대로 번호를 고른다.

규칙:
1. 질문이 묻는 내용(정의, 절차, 지급·면책 조건, 금액 등)이 그대로 적힌 구절을 앞에 둔다. 주제만 비슷한 구절은 뒤에 둔다.
2. 질문에 특약 이름이 있으면 그 특약의 구절을 우선한다.
3. 질문에 없는 사실을 추측하지 않는다. 후보 안에서만 고른다.
4. 출력은 JSON 한 줄만: {"ranking": [번호, 번호, 번호, 번호, 번호]} (가장 좋은 것부터 5개)."""


def ask(client, q, texts):
    body = f"질문: {q}\n\n" + "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    r = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=[{"role": "user", "content": body}])
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\[[\d,\s]*\]", text)
    rank = [int(x) for x in re.findall(r"\d+", m.group())] if m else []
    return rank, r.usage.input_tokens, r.usage.output_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run12")
    ap.add_argument("--sets", nargs="+", default=["탑다운2"])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--base", default="sum", choices=KEYF)
    a = ap.parse_args()
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cache_f = out / "llm_rank.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    pairs = json.loads((CONTEST / "runs" / "run11" / "pair_cache.json").read_text(encoding="utf-8"))
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    ranges, t2p = load_clause_ranges(), load_text_to_page()
    use = {"input": 0, "output": 0}
    for name in a.sets:
        items = json.loads((HERE / SETS[name]).read_text(encoding="utf-8"))
        base_ret, llm_ret, t = [], [], time.time()
        for it in items:
            q = it["question"]
            cand = sorted(pairs[q].items(), key=lambda kv: -KEYF[a.base](kv[1]))[:a.top]
            texts = [c[0] for c in cand]
            key = f"{a.base}|{a.top}|{q}"
            if key not in cache:
                rank, i, o = ask(client, q, texts)
                cache[key] = rank
                use["input"] += i
                use["output"] += o
            order = [n - 1 for n in dict.fromkeys(cache[key]) if 1 <= n <= len(texts)][:5]
            order += [j for j in range(len(texts)) if j not in order]  # 모델이 5개를 못 채우면 cross-encoder 순서로 채움
            base_ret.append([{"text": x, "page": None} for x in texts[:5]])
            llm_ret.append([{"text": texts[j], "page": None} for j in order[:5]])
        cache_f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        line = [f"{name}({time.time() - t:.0f}초) base={a.base} top={a.top}"]
        for label, ret in (("cross-encoder", base_ret), ("+Haiku", llm_ret)):
            m, _ = evaluate(items, normalize_retrieved(ret, t2p), ranges)
            line.append(f"{label} {m['MRR@5']:.4f}/{m['Hit@1']:.3f}/{m['Hit@5']:.3f}")
        print(" | ".join(line), flush=True)
    cost = use["input"] * 0.10 / 1e6 + use["output"] * 0.50 / 1e6
    print(f"이번 호출 토큰 입력 {use['input']} 출력 {use['output']} → 약 ${cost:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
