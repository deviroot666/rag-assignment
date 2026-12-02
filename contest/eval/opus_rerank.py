"""Opus 5.5 재순위(run23): run_final.py가 저장한 대회 질문별 상위 후보(cands_contest.json)를 Opus가 다시 순위 매긴다.
- Message Batches API(50% 할인)로 보내고, 끝나면 결과로 제출 파일을 만든다.
- Opus가 고른 순서(최대 5개)를 먼저 놓고, 모자라면 원래 순서로 채운다. 응답이 실패한 질문은 원래 순서 그대로.
- 근거는 policy.pdf 청크만(후보 본문). 사용자 승인: 대회 질문을 Anthropic API(Opus 5.5)로 보내는 것(2026-12-01).
사용: python eval/opus_rerank.py --src run22 --run run23 [--k 10] [--effort low]
  1단계: 배치 생성(runs/<run>/opus_batch.json에 batch id 저장) → 2단계: 같은 명령을 다시 실행하면 결과를 받아 제출 파일 생성
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.make_run01 import check_format  # noqa: E402

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0 / 2, 20.0 / 2  # 배치 50% 할인 적용($/백만 토큰)
SYSTEM = """너는 보험약관 검색 결과를 다시 순위 매기는 심사자다.
고객 질문 하나와 약관 구절 후보 여러 개가 주어진다. 각 후보 앞에는 번호와, 그 구절이 속한 약관 구간(보통약관, 특약 이름, 별첨 등)이 붙어 있다.

할 일: 질문에 대한 답의 근거 문장이 들어 있는 구절을 골라, 가장 직접적인 근거를 담은 것부터 최대 5개의 번호를 순서대로 낸다.

판단 기준:
1. 질문이 묻는 바로 그 내용(조건, 기간, 금액, 정의, 절차, 예외)을 문장으로 담은 구절을 앞에 둔다. 주제만 비슷한 구절은 뒤로 둔다.
2. 질문에 특약 이름이 있으면(줄여 쓴 이름 포함) 그 특약 구간의 구절만 정답이 될 수 있다. 같은 문구가 다른 특약이나 보통약관에 있어도 그것은 뒤로 둔다.
3. 질문에 특약 이름이 없으면 구간은 따지지 않는다.
4. 확신이 없으면 원래 순서(번호가 작을수록 검색 점수가 높음)를 존중한다.
출력은 지정된 JSON 형식만 쓴다."""
SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
          "required": ["ranking"], "additionalProperties": False}


def section_of(page, secs):
    for s in secs:
        if s["start"] <= page <= s["end"]:
            return s["name"]
    return "기타"


def build_params(q, cands, secs, effort):
    body = f"질문: {q}\n\n후보:\n" + "\n\n".join(
        f"[{n + 1}] ({section_of(c['page'], secs)}) {c['text']}" for n, c in enumerate(cands))
    return {"model": MODEL, "max_tokens": 4000, "system": SYSTEM,
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": body}]}


def main():
    import anthropic
    from dotenv import dotenv_values
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    secs = json.loads((HERE / "clause_map.json").read_text(encoding="utf-8"))["sections"]
    rows = json.loads((CONTEST / "runs" / a.src / "cands_contest.json").read_text(encoding="utf-8"))
    out = CONTEST / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    state = out / "opus_batch.json"
    if not state.exists():
        reqs = [{"custom_id": f"q{n:04d}", "params": build_params(r["question"], r["cands"][:a.k], secs, a.effort)}
                for n, r in enumerate(rows)]
        b = client.messages.batches.create(requests=reqs)
        state.write_text(json.dumps({"batch_id": b.id, "src": a.src, "k": a.k, "effort": a.effort, "model": MODEL}, ensure_ascii=False), encoding="utf-8")
        print(f"배치 생성: {b.id} ({len(reqs)}건). 끝나면 같은 명령을 다시 실행", flush=True)
        return
    info = json.loads(state.read_text(encoding="utf-8"))
    while True:
        b = client.messages.batches.retrieve(info["batch_id"])
        if b.processing_status == "ended":
            break
        print(f"진행 중: {b.request_counts}", flush=True)
        time.sleep(30)
    res, tin, tout, failed = {}, 0, 0, 0
    for r in client.messages.batches.results(info["batch_id"]):
        if r.result.type != "succeeded":
            failed += 1
            continue
        msg = r.result.message
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
        text = next((x.text for x in msg.content if x.type == "text"), "")
        try:
            res[r.custom_id] = [int(x) for x in json.loads(text)["ranking"]]
        except Exception:
            failed += 1
    results, changed = [], 0
    for n, r in enumerate(rows):
        cands = r["cands"][:info["k"]]
        rank = [x for x in res.get(f"q{n:04d}", []) if 1 <= x <= len(cands)]
        seen, order = set(), []
        for x in rank + list(range(1, len(cands) + 1)):
            if x not in seen:
                seen.add(x)
                order.append(x)
        changed += order[0] != 1
        results.append({"id": r["id"], "question": r["question"], "contexts": [cands[x - 1]["text"][:500] for x in order[:5]]})
    path = out / "submission.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    (out / "opus_rankings.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    cost = tin * PRICE_IN / 1e6 + tout * PRICE_OUT / 1e6
    print(f"성공 {len(res)} / 실패 {failed} | 1등이 바뀐 질문 {changed}/{len(rows)} | 토큰 입력 {tin} 출력 {tout} → 약 ${cost:.2f} (배치 할인 적용)")
    print("형식 검사:", "통과" if not errs else errs[:10], f"({size / 1024:.0f}KB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
