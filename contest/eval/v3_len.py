"""본문 길이 변형(리더보드 확인용): 순위와 5칸 구성은 기준(run73 또는 run75)과 똑같이 두고, 각 passage를 제한(500자) 안에서 가장 길게, 정확히 500자까지 앞뒤 균등으로 채운다.
기존 채움은 앞·뒤 이웃 청크 하나씩에서만 가져오고 마지막 공백 정리로 몇 글자 줄어 평균 496자였다. 여기서는 더 먼 이웃까지 이어서 부족분을 채운다. 정리 방식(확장 기호 정리)은 같다.
대회 형식 제한이 passage 500자라 +20%·+40% 확장은 불가능하다. API 없음, 재현 가능.
사용: python -m eval.v3_len --base run73 --run run96
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import run_config  # noqa: E402
from eval.fill import clean_ext, clean_text, fill  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.v3_slot import prepare  # noqa: E402
from eval.windows import _doc  # noqa: E402

MAXLEN = 500


def fill_max(p):
    """원문 청크 p를 가운데 두고 정확히 500자가 되도록 앞뒤 균등으로 채운 본문(문서 끝에서는 한쪽만)."""
    st = _doc()
    s, e = st["spans"][p["ci"]]
    doc = st["doc"]
    cur = clean_ext(doc[s:e])
    left = clean_ext(doc[max(0, s - 2500):s])
    right = clean_ext(doc[e:e + 2500])
    need = MAXLEN - len(cur.strip())
    f = min(need // 2, len(left))
    b = min(need - f, len(right))
    f = min(need - b, len(left))
    text = ""
    for _ in range(12):
        text = clean_text((left[len(left) - f:] if f > 0 else "") + cur + right[:max(b, 0)]).strip()
        d = MAXLEN - len(text)
        if d == 0 or (f >= len(left) and b >= len(right)):
            break
        if d > 0:  # 모자라면 뒤쪽·앞쪽에 번갈아 더한다
            add_b = min(d - d // 2, len(right) - b)
            b += add_b
            f = min(f + (d - add_b), len(left))
        else:      # 넘치면 뒤쪽에서 줄인다
            b = max(0, b + d)
    return text[:MAXLEN]


def base_rows(base):
    """[(id, 질문, [원문 청크 5개 또는 None], [기준 passage 5개])]"""
    if base == "run73":
        C, _ = prepare("contest")
        return [(r["key"], r["q"], r["src"], [t["text"] for t in r["t5"]]) for r in C]
    from eval.build_v2 import CHUNKS, POS  # run75: run68 점수 + 배치 c
    res = run_config("contest", {"scores": "run68", "arr": "c"})
    out = []
    cache = {}
    for key, q, _, t5 in res:
        src = []
        for t in t5:
            # passage가 어느 청크에서 나왔는지: 같은 쪽의 청크 중 채운 본문이 같은 것
            hit = None
            for i, c in enumerate(CHUNKS):
                if c["page"] != t["page"]:
                    continue
                if i not in cache:
                    cache[i] = fill("", {"text": c["text"][:500], "page": c["page"]}, "both", None, "ext")["text"]
                if cache[i] == t["text"]:
                    hit = {"text": c["text"][:500], "page": c["page"], "ci": i}
                    break
            src.append(hit)
        out.append((key, q, src, [t["text"] for t in t5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="run73", choices=["run73", "run75"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    rows = base_rows(a.base)
    ref = json.loads((CONTEST / "runs" / a.base / f"submission_{a.base}.json").read_text(encoding="utf-8"))["results"]
    same_base = all(r["contexts"] == [x[:500] for x in t] for r, (_, _, _, t) in zip(ref, rows))
    out, old_len, new_len, miss, contain = [], [], [], 0, 0
    for key, q, src, texts in rows:
        ctx = []
        for p, t in zip(src, texts):
            if p is None:
                miss += 1
                ctx.append(t[:500])
                continue
            n = fill_max(p)
            contain += clean_ext(p["text"]).strip() in n
            old_len.append(len(t))
            new_len.append(len(n))
            ctx.append(n)
        out.append({"id": key, "question": q, "contexts": ctx})
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{a.run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"기준 {a.base} 재현 일치: {same_base} | 원문 청크를 못 찾은 passage {miss}/1250")
    print(f"길이: 평균 {statistics.mean(old_len):.1f}자 → {statistics.mean(new_len):.1f}자 | 500자 미만 {sum(x < 500 for x in old_len)} → {sum(x < 500 for x in new_len)} | 원문 청크(정리본)가 통째로 들어 있는 passage {contain}/{len(new_len)}")
    print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | {a.base} 대비 달라진 passage {sum(x != y for r, o in zip(ref, out) for x, y in zip(r['contexts'], o['contexts']))}/1250")
    (d / "config.json").write_text(json.dumps({"run": a.run, "기준": a.base, "변경": "순위·5칸 구성은 기준과 같고 본문만 정확히 500자까지 앞뒤 균등 채움(리더보드 확인용)",
                                               "명령": "python -m eval.v3_len " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
