"""run23: 문서 쪽 Haiku 5.5 활용(doc2query). 약관 청크마다 '이 구절로 답할 수 있는 예상 질문 4개(말투 4종)'와 한 줄 설명을 만든다.
- 입력은 policy.pdf 청크 본문과 위계(특약 > 관 > 조)뿐이다. 대회 질문·평가셋은 프롬프트에 넣지 않는다. 모델은 Haiku 5.5만 사용한다.
- 결과(eval/doc_expand.json)는 청크 id별로 저장해 재현 가능하게 git에 올린다. 임베딩 입력에만 붙이고 제출 본문은 원문을 유지한다.
사용: python eval/doc_expand.py [--limit 0]  (이미 만든 청크는 건너뜀)
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
MODEL = "claude-haiku-5-5"
SYSTEM = """너는 보험약관 검색 색인 보강기다.
약관 구절 하나(위계 정보 포함)가 주어진다. 이 구절만으로 답할 수 있는 예상 질문을 4개 만들고, 구절이 무엇에 관한 내용인지 한 줄로 설명한다.

규칙:
1. 질문 4개는 말투를 다르게 한다: (1) 상담사에게 묻는 구어체 (2) 검색창에 치는 짧은 키워드 나열 (3) 고객이 자기 상황을 한두 문장으로 설명한 뒤 묻는 질문 (4) 약관 용어가 무슨 뜻인지 묻는 질문.
2. 구절의 문장을 그대로 베끼지 않고 일반 사용자가 쓸 법한 말로 바꿔 쓴다. 구절에 없는 내용은 묻지 않는다.
3. 특약 이름이 주어지면 질문 중 2개 이상에 자연스럽게 넣는다(띄어쓰기, 'A10' 같은 판 표시는 빼도 된다).
4. summary는 40자 이내 한 줄('무엇에 대한 어떤 규정인지').
5. 출력은 JSON 한 줄만: {"questions": ["...", "...", "...", "..."], "summary": "..."}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개만(시험용, 0이면 전부)")
    a = ap.parse_args()
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    out_path = HERE / "doc_expand.json"
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    jobs = [(c, m) for c, m in zip(chunks, meta) if c["id"] not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])

    def gen(job):
        c, m = job
        path = " > ".join(x for x in (m.get("section"), m.get("gwan"), m.get("jo")) if x)
        body = (f"위계: {path}\n" if path else "") + f"\n약관 구절:\n{c['text']}"
        err = "질문 3개 미만"
        for _ in range(3):
            try:
                r = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=[{"role": "user", "content": body}])
                text = "".join(b.text for b in r.content if b.type == "text")
                d = json.loads(re.search(r"\{.*\}", text, re.S).group())
                qs = [str(q).strip() for q in d["questions"] if str(q).strip()]
                if len(qs) >= 3:
                    return c["id"], {"questions": qs[:4], "summary": str(d.get("summary", "")).strip(),
                                     "usage": [r.usage.input_tokens, r.usage.output_tokens]}
            except Exception as e:  # 파싱 실패·일시 오류는 재시도
                err = e
        print("실패", c["id"], err, flush=True)
        return c["id"], None

    with ThreadPoolExecutor(4) as ex:
        for n, (cid, d) in enumerate(ex.map(gen, jobs), 1):
            if d:
                done[cid] = d
            if n % 50 == 0:  # 중간 저장(중단돼도 이어서 실행 가능)
                out_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  {n}/{len(jobs)}", flush=True)
    out_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    inp = sum(v["usage"][0] for v in done.values())
    out = sum(v["usage"][1] for v in done.values())
    print(f"청크 {len(chunks)}개 중 {len(done)}개 완료 | 토큰 입력 {inp} 출력 {out} → 약 ${inp * 0.10 / 1e6 + out * 0.50 / 1e6:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
