"""리랭커 미세조정용 학습 질문 생성(Haiku 5.5). 평가셋과 질문이 겹치지 않게 만든다.
- 청크(policy.pdf)는 모두 학습 대상이다(대회도 같은 약관 하나에서 묻는다). 다만 평가 문항의 출처 청크(source_chunk)는 쓰지 않는다.
- 한 번 호출로 말투 5가지 질문을 하나씩 만든다. 정답 근거(gold)는 청크 원문에 글자 그대로 있는 문장만 인정(코드 검증).
- 만든 질문이 평가 질문 어느 것과 글자 2-gram Jaccard 0.5 이상이면 버린다(평가 누수 방지).
- 대회 질문 250개는 쓰지 않는다. 약관 본문만 프롬프트에 넣는다. 모델은 Haiku 5.5.
사용: python eval/make_train_synth.py [--max-chunks 700] [--seed 11] → eval/train_synth.json (약관 파생이라 git 제외)
"""
import argparse
import json
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
from eval.judge import bigrams  # noqa: E402
from eval.make_eval_synth import STYLES  # noqa: E402

MODEL = "claude-haiku-5-5"
EVAL_FILES = ["eval_set.json", "eval_set_topdown.json", "eval_set_holdout.json", "eval_set_topdown2.json", "eval_set_synth.json"]
SYSTEM = """너는 보험약관 검색 학습용 질문 작성기다.
약관 구절 하나가 주어진다. 말투 5가지로 질문을 하나씩, 모두 5개 만든다. 질문마다 정답 근거 문장을 붙인다.

규칙:
1. 질문은 구절 안의 내용으로 실제로 답이 되어야 한다. 구절에 없는 내용을 묻지 않는다.
2. 구절의 문장을 질문에 그대로 베끼지 않는다. 일반 사용자가 쓸 법한 말로 바꿔 쓴다.
3. 특약 이름이 주어지면 질문 5개 중 3개 이상에 자연스럽게 넣는다(띄어쓰기를 바꾸거나 줄여 써도 된다. 예: '임플란트 특약').
4. 질문 5개는 서로 다른 내용(구절의 다른 문장)을 묻도록 한다. 가능하지 않으면 같은 내용을 다르게 묻는다.
5. gold는 구절에서 글자 그대로 복사한 연속된 문장 하나(30~200자). 바꿔 쓰지 않는다.
6. 출력은 JSON 배열 한 줄만: [{"style": "말투 이름", "question": "...", "gold": "..."}, ...]"""


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s))


def jacc(a, b):
    A, B = set(bigrams(a)), set(bigrams(b))
    return len(A & B) / max(1, len(A | B))


def main():
    import random
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chunks", type=int, default=700)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    evals = [i for f in EVAL_FILES for i in json.loads((HERE / f).read_text(encoding="utf-8"))]
    used = {i.get("source_chunk") for i in evals if i.get("source_chunk")}
    eval_q = [i["question"] for i in evals]
    pool = [k for k, c in enumerate(chunks) if c["id"] not in used and len(c["text"]) >= 150]
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    pool = pool[:a.max_chunks] * a.rounds  # 청크마다 rounds번 호출(질문이 매번 달라짐)
    from dotenv import dotenv_values
    import anthropic
    client = anthropic.Anthropic(api_key=dotenv_values(CONTEST.parent / ".env")["CLAUDE_API_KEY"])
    styles = "\n".join(f"- {k}: {v}" for k, v in STYLES.items())

    def gen(k):
        c, m = chunks[k], meta[k]
        sec = m["section"] if m["kind"] == "special" else None
        body = f"말투 5가지:\n{styles}\n" + (f"특약 이름: {sec}\n" if sec else "") + f"\n약관 구절:\n{c['text']}"
        for _ in range(2):
            try:
                r = client.messages.create(model=MODEL, max_tokens=8000, system=SYSTEM, messages=[{"role": "user", "content": body}])
            except Exception:
                continue
            text = "".join(b.text for b in r.content if b.type == "text")
            mm = re.search(r"\[.*\]", text, re.S)
            try:
                arr = json.loads(mm.group())
            except Exception:
                continue
            out = []
            for d in arr:
                g, q = str(d.get("gold") or "").strip(), str(d.get("question") or "").strip()
                if len(g) >= 20 and q and norm(g) in norm(c["text"]):
                    out.append({"type": str(d.get("style") or ""), "question": q, "gold_text": g, "page": c["page"],
                                "special_clause": sec, "section": m["section"], "kind": m["kind"], "source_chunk": c["id"]})
            return out, (r.usage.input_tokens, r.usage.output_tokens)
        return [], (0, 0)

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(gen, pool))
    rows, inp, outp = [], 0, 0
    for out, (i, o) in res:
        rows += out
        inp += i
        outp += o
    kept = [r for r in rows if max(jacc(r["question"], q) for q in eval_q) < 0.5]
    for n, r in enumerate(kept):
        r["qid"] = f"tr{n + 1:04d}"
    (HERE / "train_synth.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"청크 {len(pool)}개 호출 → 검증 통과 {len(rows)}문항, 평가 질문과 비슷해 버림 {len(rows) - len(kept)} → 저장 {len(kept)}")
    print(f"종류 {dict(Counter(r['kind'] for r in kept))} | 말투 {dict(Counter(r['type'] for r in kept))}")
    print(f"토큰 입력 {inp} 출력 {outp} → 약 ${inp * 0.10 / 1e6 + outp * 0.50 / 1e6:.4f} (Haiku 5.5 단가 rag/eval/pricing.py: 입력 $0.10/M, 출력 $0.50/M)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
