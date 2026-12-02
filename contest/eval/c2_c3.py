"""C2 재순위 입력 길이 점검, C3 상위 5개 내부 겹침 (CPU, 토크나이저만 사용, 수정 없음, API 없음).
C2: 대회 질문 × run54 상위 20개 쌍의 토큰 수. nano는 (질문, 접두어+원문 청크) 쌍 인코딩, base는 대화 템플릿에 넣은 전체 프롬프트(접두어+확장 정리 본문).
C3: run54 대회 파일의 1·2위 passage 2-gram 겹침, 자체 셋에서 1·2위가 50% 이상 겹치는 문항의 정답 여부.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.judge import bigrams  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402
from eval.select5 import select5  # noqa: E402

MAXLEN = 512
TEMPLATE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
            "<Query>: {q}\n<Document>: {d}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def overlap(a, b):
    x, y = bigrams(a), bigrams(b)
    inter = sum(min(c, y[k]) for k, c in x.items())
    return inter / max(1, min(sum(x.values()), sum(y.values())))


def main():
    from transformers import AutoTokenizer
    chunks = sorted(json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8")), key=lambda x: x["id"])
    meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    sc = json.loads((CONTEST / "runs/run54/scores_contest.json").read_text(encoding="utf-8"))
    pairs = []
    for r in sc:
        rows = [{"text": chunks[c["ci"]]["text"][:500], "page": c["page"], "score": c["score"], "ci": c["ci"]} for c in r["cands"]]
        ci = {(p["text"], p["page"]): p["ci"] for p in rows}
        for p in rerank_filtered(r["question"], rows, len(rows), k=20, detector=detect_fuzzy):
            pairs.append((r["question"], ci[(p["text"], p["page"])]))
    print(f"## C2 (대회 질문 250 × 상위 20 = {len(pairs)}쌍, 두 모델 모두 max_length={MAXLEN}으로 실행 중)")
    tn = AutoTokenizer.from_pretrained("nlpai-lab/KURE-Reranker-nano")
    tb = AutoTokenizer.from_pretrained("nlpai-lab/KURE-Reranker-base")
    qs = sorted({q for q, _ in pairs})
    for name, tok, mk in (("nano (접두어 + 원문 청크)", tn, lambda q, i: None), ("base (템플릿 + 접두어 + 확장 정리 본문)", tb, None)):
        tot, pre, qlen, doc = [], [], [], []
        qtok = {q: len(tok(q, add_special_tokens=False)["input_ids"]) for q in qs}
        ptok = {i: len(tok(_prefix(meta[i], "path"), add_special_tokens=False)["input_ids"]) for i in {i for _, i in pairs}}
        if name.startswith("nano"):
            dtok = {i: len(tok(chunks[i]["text"][:500], add_special_tokens=False)["input_ids"]) for i in ptok}
            over = len(tok("a", "b")["input_ids"]) - len(tok("a", add_special_tokens=False)["input_ids"]) - len(tok("b", add_special_tokens=False)["input_ids"])
        else:
            dtok = {i: len(tok(clean_ext(chunks[i]["text"][:500]).strip(), add_special_tokens=False)["input_ids"]) for i in ptok}
            over = len(tok(TEMPLATE.format(q="", d=""), add_special_tokens=False)["input_ids"])
        for q, i in pairs:
            tot.append(qtok[q] + ptok[i] + dtok[i] + over)
            pre.append(ptok[i])
            qlen.append(qtok[q])
            doc.append(dtok[i])
        cut = [t for t in tot if t > MAXLEN]
        print(f" {name}: 전체 토큰 중앙값 {statistics.median(tot):.0f}, 90% {pct(tot, 0.9)}, 최대 {max(tot)} | {MAXLEN} 초과(잘림) {len(cut)}쌍 ({len(cut) / len(tot):.1%}), 초과분 평균 {statistics.mean(t - MAXLEN for t in cut) if cut else 0:.0f}토큰"
              f" | 구성 평균: 질문 {statistics.mean(qlen):.0f}, 위계 접두어 {statistics.mean(pre):.0f}(최대 {max(pre)}), 본문 {statistics.mean(doc):.0f}(최대 {max(doc)}), 틀·특수토큰 {over}")
    print("  참고: base는 프롬프트 끝의 답변 틀(<|im_start|>assistant ...)이 본문 뒤에 있어, 길이를 넘으면 오른쪽에서 잘릴 때 이 틀이 잘려 점수가 망가질 수 있음(초과 쌍이 있을 때만 해당)")

    print("\n## C3 상위 5개 내부 겹침 (채운 뒤 passage, 2-gram 겹침 = 교집합 / 짧은 쪽)")
    sub = json.loads((CONTEST / "runs/run54/submission.json").read_text(encoding="utf-8"))["results"]
    ov = [overlap(r["contexts"][0], r["contexts"][1]) for r in sub]
    print(f" run54 대회 파일 250문항 1·2위 겹침: 중앙값 {statistics.median(ov):.2f}, 구간별", {f"{lo:.1f}~{hi:.1f}": sum(lo <= x < hi for x in ov) for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01))},
          f"| 50% 이상 겹치는 문항 {sum(x >= 0.5 for x in ov)}")
    anyov = [max(overlap(a, b) for i, a in enumerate(r["contexts"]) for b in r["contexts"][i + 1:]) for r in sub]
    print(f" 상위 5개 중 어느 두 개든 50% 이상 겹치는 문항 {sum(x >= 0.5 for x in anyov)}")
    ranges = load_clause_ranges()
    data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
    files = {**SETS, "synth": "eval_set_synth_clean.json"}
    st = Counter()
    for name, f in files.items():
        for it, rows in zip(json.loads((HERE / f).read_text(encoding="utf-8")), data[name]):
            top = select5(it["question"], rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy), "base")
            ok = [passage_ok(it, p, ranges) for p in top]
            st["전체"] += 1
            if overlap(top[0]["text"], top[1]["text"]) >= 0.5:
                st["1·2위 50% 이상 겹침"] += 1
                st["  1위 정답"] += ok[0]
                st["  1위 오답, 2위 정답"] += (not ok[0]) and ok[1]
                st["  둘 다 오답"] += (not ok[0]) and (not ok[1])
                st["  둘 다 오답이고 3~5위에 정답"] += (not ok[0]) and (not ok[1]) and any(ok[2:])
            else:
                st["겹치지 않음: 1위 오답, 2위 정답"] += (not ok[0]) and ok[1]
    print(" 자체 셋(run54 방식, 후보 100개) 427문항:", dict(st))


if __name__ == "__main__":
    main()
