"""본문 변형 비교(순위·5칸은 run73 그대로). 변형마다 본문을 가공한 뒤 생긴 자리에 앞뒤 본문을 균등하게 더 채워 500자를 맞춘다.
  ws1     연속된 공백·줄바꿈을 공백 한 칸으로(읽을 수 있는 원문 형태) — run101
  nospace 공백 전부 제거 — run100과 같은 생각(채움 방식은 이 파일의 공통 방식)
  punct   ws1 + 문장부호(유니코드 P류) 제거
  rep     ws1 + 한 passage 안에서 앞에 나온 20자 이상 구간이 다시 나오면 뒤쪽을 제거
  nospace+punct, nospace+rep 도 참고로 계산
보고: 대회 passage의 채점에 쓰이는 평균 글자 수(정규화 후), synth 고침/깸/순증. API·GPU 없음.
사용: python -m eval.v3_body [--run run101]   # --run은 ws1 대회 파일만 만든다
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
from eval.judge import normalize  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.v3_slot import prepare  # noqa: E402
from eval.windows import _doc  # noqa: E402

MAXLEN = 500
WS = re.compile(r"\s+")


def t_ws1(t):
    return WS.sub(" ", t)


def t_nospace(t):
    return WS.sub("", t)


def t_punct(t):
    return "".join(ch for ch in t if unicodedata.category(ch)[0] != "P")


def t_rep(t, w=20):
    seen, mark = set(), [False] * len(t)
    for i in range(len(t) - w + 1):
        g = t[i:i + w]
        if g in seen:
            for j in range(i, i + w):
                mark[j] = True
        seen.add(g)
    return "".join(ch for ch, m in zip(t, mark) if not m)


VARIANTS = {
    "ws1": lambda t: t_ws1(t).strip(),
    "nospace": t_nospace,
    "ws1+punct": lambda t: t_ws1(t_punct(t)).strip(),
    "ws1+rep": lambda t: t_rep(t_ws1(t).strip()),
    "nospace+punct": lambda t: t_nospace(t_punct(t)),
    "nospace+rep": lambda t: t_rep(t_nospace(t)),
}


def fill_var(p, T):
    """원문 청크 p를 가운데 두고 가공 T를 적용한 본문이 500자가 되도록 앞뒤를 같은 폭으로 넓힌 뒤, 넘치는 글자는 앞뒤에서 반씩 잘라 낸다."""
    st = _doc()
    s, e = st["spans"][p["ci"]]
    doc = st["doc"]
    cur = clean_ext(doc[s:e])
    left = clean_ext(doc[max(0, s - 5000):s])
    right = clean_ext(doc[e:e + 5000])
    k, text = 0, T(cur)
    while len(text) < MAXLEN and (k < len(left) or k < len(right)):
        k += 8
        text = T((left[-k:] if k else "") + cur + right[:k])
    over = len(text) - MAXLEN
    if over > 0:
        text = text[over // 2: len(text) - (over - over // 2)]
    return text.strip() if T is VARIANTS["ws1"] else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    R, _ = prepare("synth")
    C, _ = prepare("contest")
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    old = {r["key"]: rank(r["it"], r["t5"]) for r in R}
    n = len(R)
    m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    base_kept = statistics.mean(len(normalize(t["text"])) for r in C for t in r["t5"])
    multi = sum(bool(re.search(r"\s{2,}|\n", t["text"])) for r in C for t in r["t5"])
    print(f"run73: 대회 passage의 채점 글자 수 평균 {base_kept:.1f}자 | 연속 공백이나 줄바꿈이 남아 있는 passage {multi}/1250 | synth Hit@1 {m(old)[0]:.3f} / Hit@5 {m(old)[1]:.3f} / MRR@5 {m(old)[2]:.4f}")
    ctx_ws1 = None
    for name, T in VARIANTS.items():
        new = {}
        for r in R:
            n5 = [{"text": fill_var(p, T), "page": p["page"]} if p is not None else t for p, t in zip(r["src"], r["t5"])]
            new[r["key"]] = rank(r["it"], n5)
        ctx = [[fill_var(p, T) if p is not None else t["text"] for p, t in zip(r["src"], r["t5"])] for r in C]
        kept = statistics.mean(len(normalize(x)) for c in ctx for x in c)
        ln = statistics.mean(len(x) for c in ctx for x in c)
        fix = sum(new[k] == 1 and old[k] != 1 for k in old)
        brk = sum(old[k] == 1 and new[k] != 1 for k in old)
        ch = ", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음"
        print(f"{name:14s} 채점 글자 수 {kept:.1f}자 ({kept - base_kept:+.1f}), 본문 길이 {ln:.1f}자 | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f}"
              f" | 순위 오름 {sum((new[k] or 9) < (old[k] or 9) for k in old)} / 내림 {sum((new[k] or 9) > (old[k] or 9) for k in old)} | 바뀐 문항: {ch}", flush=True)
        if name == "ws1":
            ctx_ws1 = ctx
    if a.run:
        out = [{"id": r["key"], "question": r["q"], "contexts": c} for r, c in zip(C, ctx_ws1)]
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        cmp = {}
        for other in ("run73", "run96"):
            ref = json.loads((CONTEST / f"runs/{other}/submission_{other}.json").read_text(encoding="utf-8"))["results"]
            cmp[other] = sum(x != y for r0, r1 in zip(ref, out) for x, y in zip(r0["contexts"], r1["contexts"]))
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | 본문이 다른 passage: run73 대비 {cmp['run73']}/1250, run96 대비 {cmp['run96']}/1250")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run73", "변경": "순위·5칸은 run73과 같고, 연속된 공백·줄바꿈을 공백 한 칸으로 줄인 뒤 앞뒤 본문을 같은 폭으로 더 채워 500자(읽을 수 있는 원문 형태 유지)",
                                                   "명령": "python -m eval.v3_body --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
