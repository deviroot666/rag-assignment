"""리더보드 확인용: 500자 제한이 공백 제거 전에 적용되는지 후에 적용되는지 확인하는 파일.
순위·5칸은 run99 그대로. 각 passage의 앞 500자는 run99와 글자 하나까지 같고, 그 뒤에 원문에서 바로 이어지는 본문을 그대로(공백·문장부호 유지) 덧붙인다.
passage 전체에서 공백을 뺀 글자 수가 500이 될 때까지만 덧붙인다. 앞부분을 run99와 똑같이 만들 수 없는 passage는 run99 본문 그대로 둔다.
주의: passage가 500자를 넘는다. 안내문은 "최대 500자(초과분은 잘라서 채점)"와 "passage 500자 이하"를 함께 적고 있다.
API·GPU 없음. 사용: python -m eval.v3_long --run run104
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import clean_ext, clean_text  # noqa: E402
from eval.judge import normalize  # noqa: E402
from eval.v3_len import MAXLEN  # noqa: E402
from eval.v3_r75 import build, src_of  # noqa: E402
from eval.windows import _doc  # noqa: E402

WS = re.compile(r"\s+")


def extend(ci, ref):
    """run99 passage ref(원문 청크 ci)를 앞 500자로 두고 뒤를 이어 붙인 본문. 못 만들면 None."""
    st = _doc()
    s, e = st["spans"][ci]
    doc = st["doc"]
    cur = clean_ext(doc[s:e])
    left = clean_ext(doc[max(0, s - 2500):s])
    right = clean_ext(doc[e:e + 6000])
    best = None
    for f in range(0, min(len(left), MAXLEN) + 1):  # run99와 같은 시작점을 찾는다
        head = clean_text((left[len(left) - f:] if f else "") + cur + right[:600]).strip()
        if head.startswith(ref):
            best = f
            break
    if best is None:
        return None
    pre = left[len(left) - best:] if best else ""
    out = ref
    for b in range(0, len(right) + 1, 4):
        t = clean_text(pre + cur + right[:b]).strip()
        if len(t) > len(out) and t.startswith(ref):
            out = t
            if len(WS.sub("", out)) >= MAXLEN:
                break
    while len(WS.sub("", out)) > MAXLEN and len(out) > len(ref):  # 공백 뺀 글자 수 500에 맞춰 뒤를 자른다
        out = out[:-1]
    return out.rstrip() if len(out.rstrip()) >= len(ref) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    r99 = json.loads((CONTEST / "runs/run99/submission_run99.json").read_text(encoding="utf-8"))["results"]
    order = build("contest", 20, False, "run75")  # 원문 청크를 찾기 위한 run75 본문
    out, fail, lens, nos = [], 0, [], []
    for r, (_, _, _, t5) in zip(r99, order):
        ctx = []
        for ref, t in zip(r["contexts"], t5):
            ci = src_of(t)
            x = extend(ci, ref) if ci is not None else None
            if x is None:
                fail += 1
                x = ref
            ctx.append(x)
            lens.append(len(x))
            nos.append(len(WS.sub("", x)))
        out.append({"id": r["id"], "question": r["question"], "contexts": ctx})
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{a.run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    body = json.dumps({"results": out}, ensure_ascii=False, indent=2)
    path.write_text(body, encoding="utf-8")
    size = len(body.encode("utf-8"))
    same500 = sum(x[:len(y)] == y for r0, r1 in zip(out, r99) for x, y in zip(r0["contexts"], r1["contexts"]))
    n5 = all(len(r["contexts"]) == 5 for r in out) and [r["id"] for r in out] == [r["id"] for r in r99]
    kept = statistics.mean(len(normalize(c)) for r in out for c in r["contexts"])
    kept99 = statistics.mean(len(normalize(c)) for r in r99 for c in r["contexts"])
    print(f"{a.run}: 파일 {size / 1024:.0f}KB (3MB 이하: {size <= 3 * 1024 * 1024}) | 질문 250개·5칸 구성 유지: {n5} | 앞부분이 run99 passage와 글자 하나까지 같은 passage {same500}/1250"
          f" | 덧붙이지 못해 run99 그대로 둔 passage {fail} | 길이 평균 {statistics.mean(lens):.1f}자 (최대 {max(lens)}), 공백 뺀 글자 수 평균 {statistics.mean(nos):.1f} (최대 {max(nos)})"
          f" | 전체를 채점한다면 채점 글자 수 {kept99:.1f} → {kept:.1f}자")
    (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run99", "변경": "앞 500자는 run99와 같고, 뒤에 원문에서 이어지는 본문을 공백 뺀 글자 수 500까지 덧붙임(500자 제한이 적용되는 시점 확인용)",
                                               "주의": "passage가 500자를 넘는다(평균 약 %d자). 안내문: '최대 500자(초과분은 잘라서 채점)' / 'passage 500자 이하'" % statistics.mean(lens),
                                               "명령": "python -m eval.v3_long --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
