"""채점 규칙(대회 사이트 '채점 방식': NFKC 정규화 후 공백·문장부호 제거 → 글자 2-gram, 중복 개수 반영 포함률 0.7 이상) 기준 본문 분석과 공백 제거 본문.
 1) synth 정답 근거 길이 분포
 2) run73 대회 제출 파일 passage 구성(공백, 기호, 한 passage 안의 반복 구간)
 3) synth에서 정답 포함률이 0.6 이상 0.7 미만인 문항 수(1위 passage, 5칸 최대)
 4) 공백 제거 본문: 순위·5칸 구성은 run73 그대로, 본문에서 공백·줄바꿈을 모두 빼고 생긴 자리에 앞뒤 본문을 균등하게 더 채워 정확히 500자 → synth 고침/깸
 5) --run <이름> 을 주면 같은 방식의 대회 파일을 만든다(이미 있으면 덮어쓰지 않음).
API·GPU 없음, 저장된 점수만 사용, 재현 가능. 사용: python -m eval.v3_space [--run run100]
"""
import argparse
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.judge import coverage, normalize  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.v3_slot import prepare  # noqa: E402
from eval.windows import _doc  # noqa: E402

MAXLEN = 500
WS = re.compile(r"\s+")


def nospace(t):
    return WS.sub("", t)


def fill_nospace(p):
    """원문 청크 p를 가운데 두고, 공백을 모두 뺀 글자로 정확히 500자가 되도록 앞뒤 균등으로 채운 본문."""
    st = _doc()
    s, e = st["spans"][p["ci"]]
    doc = st["doc"]
    cur = nospace(clean_ext(doc[s:e]))
    left = nospace(clean_ext(doc[max(0, s - 4000):s]))
    right = nospace(clean_ext(doc[e:e + 4000]))
    need = MAXLEN - len(cur)
    if need <= 0:
        return cur[:MAXLEN]
    f = min(need // 2, len(left))
    b = min(need - f, len(right))
    f = min(need - b, len(left))
    return ((left[len(left) - f:] if f > 0 else "") + cur + right[:b])[:MAXLEN]


def repeated_chars(t, w=20):
    """한 passage 안에서 앞에 이미 나온 20자 구간이 다시 나오는 부분의 글자 수."""
    seen, mark = set(), [False] * len(t)
    for i in range(len(t) - w + 1):
        g = t[i:i + w]
        if g in seen:
            for j in range(i, i + w):
                mark[j] = True
        seen.add(g)
    return sum(mark)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    # 1) synth 정답 근거 길이
    items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
    raw = [len(it["gold_text"]) for it in items]
    nor = [len(normalize(it["gold_text"])) for it in items]
    q = lambda v, x: sorted(v)[int(len(v) * x)]  # noqa: E731
    print(f"1) synth 정답 근거 {len(items)}개: 글자 수 평균 {statistics.mean(raw):.0f} / 중앙 {statistics.median(raw):.0f} / 최소 {min(raw)} / 90% {q(raw, 0.9)} / 최대 {max(raw)}"
          f" | 정규화(공백·문장부호 제거) 후 평균 {statistics.mean(nor):.0f} / 최대 {max(nor)} | 500자 초과 {sum(x > 500 for x in raw)} / 710자 초과 {sum(x > 710 for x in raw)}")
    # 2) run73 대회 passage 구성
    sub = json.loads((CONTEST / "runs/run73/submission_run73.json").read_text(encoding="utf-8"))["results"]
    ps = [c for r in sub for c in r["contexts"]]
    cat = lambda ch: unicodedata.category(ch)[0]  # noqa: E731
    ws = [sum(ch.isspace() for ch in p) for p in ps]
    pun = [sum(cat(ch) == "P" for ch in unicodedata.normalize("NFKC", p)) for p in ps]
    sym = [sum(cat(ch) == "S" for ch in unicodedata.normalize("NFKC", p)) for p in ps]
    kept = [len(normalize(p)) for p in ps]
    rep = [repeated_chars(p) for p in ps]
    print(f"2) run73 대회 passage {len(ps)}개: 평균 길이 {statistics.mean(map(len, ps)):.1f}자 | 공백·줄바꿈 {statistics.mean(ws):.1f}자 ({statistics.mean(ws) / 5:.1f}%) | 문장부호(채점에서 빠짐) {statistics.mean(pun):.1f}자"
          f" | 기호 S류(<, >, +, ~ 등. 채점에서 빠지는지 미확인) {statistics.mean(sym):.1f}자 | 채점에 쓰이는 글자(정규화 후) {statistics.mean(kept):.1f}자"
          f" | 반복 구간(앞에 나온 20자 이상이 다시 나옴) 평균 {statistics.mean(rep):.1f}자, 반복이 있는 passage {sum(x > 0 for x in rep)}개")
    # 3) synth 포함률 0.6~0.7
    R, _ = prepare("synth")
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    c1 = [coverage(r["it"]["gold_text"], r["t5"][0]["text"]) for r in R]
    c5 = [max(coverage(r["it"]["gold_text"], t["text"]) for t in r["t5"]) for r in R]
    band = lambda v: sum(0.6 <= x < 0.7 for x in v)  # noqa: E731
    old = {r["key"]: rank(r["it"], r["t5"]) for r in R}
    print(f"3) synth {len(R)}문항, run73 본문: 1위 passage의 정답 포함률이 0.6 이상 0.7 미만 {band(c1)}문항 (0.5~0.6 {sum(0.5 <= x < 0.6 for x in c1)}, 0.7 이상 {sum(x >= 0.7 for x in c1)})"
          f" | 5칸 중 최대 포함률이 0.6 이상 0.7 미만 {band(c5)}문항 (0.5~0.6 {sum(0.5 <= x < 0.6 for x in c5)}, 0.7 이상 {sum(x >= 0.7 for x in c5)})")
    # 4) 공백 제거 본문
    new, c1n, c5n = {}, [], []
    for r in R:
        n5 = [{"text": fill_nospace(p), "page": p["page"]} if p is not None else t for p, t in zip(r["src"], r["t5"])]
        new[r["key"]] = rank(r["it"], n5)
        c1n.append(coverage(r["it"]["gold_text"], n5[0]["text"]))
        c5n.append(max(coverage(r["it"]["gold_text"], t["text"]) for t in n5))
    n = len(R)
    m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    fix = sum(new[k] == 1 and old[k] != 1 for k in old)
    brk = sum(old[k] == 1 and new[k] != 1 for k in old)
    print(f"4) 공백 제거 본문(순위는 run73 그대로): Hit@1 {m(old)[0]:.3f} → {m(new)[0]:.3f} / Hit@5 {m(old)[1]:.3f} → {m(new)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → {m(new)[2]:.4f}"
          f" | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | 5위 밖→안 {sum(old[k] is None and new[k] is not None for k in old)} / 안→밖 {sum(old[k] is not None and new[k] is None for k in old)}"
          f" | 순위가 오른 문항 {sum((new[k] or 9) < (old[k] or 9) for k in old)} / 내린 문항 {sum((new[k] or 9) > (old[k] or 9) for k in old)}")
    print(f"   1위 포함률 0.6~0.7: {band(c1)} → {band(c1n)}문항 | 5칸 최대 0.6~0.7: {band(c5)} → {band(c5n)}문항 | 5위 밖 4문항: "
          + ", ".join(f"{k} {old[k]}→{new[k]}" for k in ("sy038", "sy123", "sy183", "sy245")))
    changed = [k for k in old if old[k] != new[k]]
    print("   순위가 바뀐 문항:", ", ".join(f"{k} {old[k]}→{new[k]}" for k in changed) or "없음")
    if a.run:
        C, _ = prepare("contest")
        out, miss, lens = [], 0, []
        for r in C:
            ctx = []
            for p, t in zip(r["src"], r["t5"]):
                if p is None:
                    miss += 1
                    ctx.append(nospace(t["text"])[:MAXLEN])
                else:
                    ctx.append(fill_nospace(p))
                lens.append(len(ctx[-1]))
            out.append({"id": r["key"], "question": r["q"], "contexts": ctx})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        same_order = sum(nospace(x)[:60] in y or y[:60] in nospace(x) or nospace(x)[200:260] in y for r0, r1 in zip(sub, out) for x, y in zip(r0["contexts"], r1["contexts"]))
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 평균 {statistics.mean(lens):.1f}자(공백 없음), 원문 청크를 못 찾은 passage {miss}/1250,"
              f" run73의 같은 칸과 본문이 겹치는 passage {same_order}/1250")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run73", "변경": "순위·5칸 구성은 run73과 같고, 본문에서 공백·줄바꿈을 모두 빼고 생긴 자리에 앞뒤 본문을 균등하게 더 채움(공백 없는 500자)",
                                                   "근거": "대회 사이트 채점 방식: NFKC 정규화 후 공백·문장부호 제거, 글자 2-gram 포함률 0.7 이상",
                                                   "주의": "제출 형식 안내는 contexts를 'passage 원문 문자열'이라고 적고 있다. 공백을 모두 뺀 본문이 허용되는지 규칙 확인 후 제출",
                                                   "명령": "python -m eval.v3_space --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
