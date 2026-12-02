"""run11: 질문 재작성. 구어체 질문을 약관 본문의 용어·문체로 바꾼 검색문을 만든다 (Haiku 5.5만 사용).
- 규칙: 질문에 있는 정보는 유지, 질문에 없는 사실은 지어내지 않음. policy.pdf 내용이나 평가셋 정답은 프롬프트에 넣지 않는다.
- 결과를 runs/run11/rewrites.json에 질문 문자열 -> 재작성문으로 저장한다(다시 실행하면 저장된 것은 호출하지 않음).
사용: python eval/query_rewrite.py [--dry-run]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
OUT = CONTEST / "runs" / "run11" / "rewrites.json"
MODEL = "claude-haiku-5-5"
SETS = ["eval_set.json", "eval_set_topdown.json", "eval_set_holdout.json", "eval_set_topdown2.json"]

# 프롬프트는 모든 호출에서 동일하게 유지한다.
SYSTEM = """너는 한국 보험약관 검색용 질문 변환기다.
사용자가 일상 말투로 쓴 질문을, 약관 본문에서 쓰는 용어와 문체로 바꾼 검색문 하나로 출력한다.

규칙:
1. 질문에 있는 정보(대상, 조건, 특약 이름, 숫자)는 하나도 빼지 않는다.
2. 질문에 없는 사실, 숫자, 결론을 지어내지 않는다.
3. 구어체(예: ~가 뭐예요, ~돼요?, ~얼마예요)를 약관 문체(예: ~란, ~하는 경우, ~을 지급하지 않습니다)로 바꾸고, 같은 뜻의 약관 용어가 있으면 함께 적는다.
4. 한두 문장으로, 설명이나 따옴표 없이 검색문만 출력한다."""


def load_questions():
    qs = []
    for f in SETS:
        qs += [i["question"] for i in json.loads((HERE / f).read_text(encoding="utf-8"))]
    return list(dict.fromkeys(qs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cache = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = [q for q in load_questions() if q not in cache]
    print(f"질문 {len(load_questions())}개, 저장된 재작성 {len(cache)}개, 새로 호출 {len(todo)}회")
    if a.dry_run or not todo:
        return
    from dotenv import dotenv_values
    import anthropic
    key = dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"]
    client = anthropic.Anthropic(api_key=key)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    usage = {"input": 0, "output": 0}
    t = time.time()
    for n, q in enumerate(todo, 1):
        r = client.messages.create(model=MODEL, max_tokens=300, system=SYSTEM,
                                   messages=[{"role": "user", "content": q}])
        cache[q] = r.content[0].text.strip()
        usage["input"] += r.usage.input_tokens
        usage["output"] += r.usage.output_tokens
        if n % 20 == 0 or n == len(todo):
            OUT.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{n}/{len(todo)} ({time.time() - t:.0f}초)", flush=True)
    cost = usage["input"] * 0.10 / 1e6 + usage["output"] * 0.50 / 1e6
    print(f"토큰 입력 {usage['input']} 출력 {usage['output']} → 비용 약 ${cost:.4f} (Haiku 5.5 단가 0.10/0.50 USD per 1M)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
