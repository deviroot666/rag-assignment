"""대안 A: Haiku 5.5로 만드는 대량 자동 평가셋(eval_set_synth.json). 사람이 질문·정답을 쓰지 않는다.
- 무작위(seed 고정) 청크를 종류별로 뽑아(기존 평가셋에 쓴 청크 제외), 말투 5가지로 질문과 정답 근거 문장을 생성한다.
- 정답 근거(gold_text)는 청크 원문에 그대로 들어 있는 문장만 인정한다(코드가 검증). 특약 청크는 special_clause를 구획 이름으로 둔다.
- 대회 질문은 사용하지 않는다. 약관 청크 본문(policy.pdf)만 프롬프트에 넣는다. 모델은 Haiku 5.5만 사용한다.
사용: python eval/make_eval_synth.py [--n 300] [--seed 7]
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
MODEL = "claude-haiku-5-5"
STYLES = {
    "구어체": "고객이 상담사에게 묻듯 일상 말투로 쓴다.",
    "키워드": "검색창에 치는 짧은 키워드 나열로 쓴다(조사·어미 최소, 12자 안팎).",
    "상황설명": "고객이 자기 상황을 한두 문장으로 설명한 뒤 묻는다.",
    "용어질문": "약관 용어나 표현이 무슨 뜻인지, 어떤 경우를 말하는지 묻는다.",
    "모호한짧은질문": "대상이 불분명하게 한 문장으로 짧게 묻는다(예: '그거 언제까지 돼요?' 처럼 구체어는 하나만).",
}
QUOTA = {"main": 0.35, "special": 0.40, "appendix": 0.15, "front": 0.10}
SYSTEM = """너는 보험약관 검색 평가용 질문 작성기다.
약관 구절 하나와 질문 말투가 주어진다. 이 구절 안의 내용으로 답할 수 있는 질문 하나와, 정답 근거가 되는 문장을 만든다.

규칙:
1. 질문은 구절 안의 내용으로 실제로 답이 되어야 한다. 구절에 없는 내용을 묻지 않는다.
2. 구절의 문장을 질문에 그대로 베끼지 않는다. 일반 사용자가 쓸 법한 말로 바꿔 쓴다.
3. 특약 이름이 주어지면 질문에 자연스럽게 포함한다(띄어쓰기, 'A10' 같은 판 표시는 빼도 된다).
4. gold는 구절에서 글자 그대로 복사한 연속된 문장 하나(30~200자). 바꿔 쓰지 않는다.
5. 출력은 JSON 한 줄만: {"question": "...", "gold": "..."}"""


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    used = set()
    for f in ("eval_set.json", "eval_set_holdout.json"):
        used |= {i.get("source_chunk") for i in json.loads((HERE / f).read_text(encoding="utf-8"))}
    rng = random.Random(a.seed)
    pool = {k: [i for i, m in enumerate(meta) if m["kind"] == k and chunks[i]["id"] not in used and len(chunks[i]["text"]) >= 200] for k in QUOTA}
    picks = []
    for k, q in QUOTA.items():
        picks += rng.sample(pool[k], min(len(pool[k]), round(a.n * q)))
    rng.shuffle(picks)
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    style_names = list(STYLES)

    def gen(job):
        n, i = job
        c, m = chunks[i], meta[i]
        style = style_names[n % len(style_names)]
        sec = m["section"] if m["kind"] == "special" else None
        body = f"말투: {style} - {STYLES[style]}\n" + (f"특약 이름: {sec}\n" if sec else "") + f"\n약관 구절:\n{c['text']}"
        for _ in range(2):
            r = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=[{"role": "user", "content": body}])
            text = "".join(b.text for b in r.content if b.type == "text")
            mm = re.search(r"\{.*\}", text, re.S)
            try:
                d = json.loads(mm.group())
            except Exception:
                continue
            g, q = str(d.get("gold") or "").strip(), str(d.get("question") or "").strip()
            if len(g) >= 20 and q and norm(g) in norm(c["text"]):
                return {"qid": f"sy{n + 1:03d}", "type": style, "question": q, "gold_text": g, "page": str(c["page"]),
                        "special_clause": sec, "section": m["section"], "kind": m["kind"], "source_chunk": c["id"],
                        "usage": [r.usage.input_tokens, r.usage.output_tokens]}
        return None

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(gen, enumerate(picks)))
    ok = [r for r in res if r]
    inp, out = sum(r["usage"][0] for r in ok), sum(r["usage"][1] for r in ok)
    for r in ok:
        r.pop("usage")
    (HERE / "eval_set_synth.json").write_text(json.dumps(ok, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"요청 {len(picks)}개 → 검증 통과 {len(ok)}개 | 종류 {dict(Counter(r['kind'] for r in ok))} | 말투 {dict(Counter(r['type'] for r in ok))}")
    print(f"토큰 입력 {inp} 출력 {out} (성공분만) → 약 ${inp * 0.10 / 1e6 + out * 0.50 / 1e6:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
