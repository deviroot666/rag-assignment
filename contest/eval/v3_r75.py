"""run99(전체 청크 nano 점수 run68 + 배치 c + 정확히 500자 채움) 기준 변형. 옵션이 없으면 run99 제출 파일과 같아야 한다. seed 42, API 없음.
  --k 50       KURE-base가 채점하는 후보를 nano 상위 20개 → 상위 k개로 넓힌다(나머지는 run75와 같음). 없는 base 점수는 GPU로 계산해 runs/v2/에 저장.
  --nospace    순위·5칸은 그대로 두고 본문에서 공백·줄바꿈을 모두 빼고 앞뒤 본문을 더 채운다(run100 방식).
  --synth      synth 242문항에서 run75 설정 대비 고침/깸도 계산(참고용. 후보 범위를 넓히는 변경은 synth로 기각하지 않는다).
사용: python -m eval.v3_r75 --k 50 --run run102
      python -m eval.v3_r75 --nospace --run run103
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
import eval.build_v2 as B  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import fill  # noqa: E402
from eval.judge import normalize  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.v3_len import fill_max  # noqa: E402
from eval.v3_space import fill_nospace  # noqa: E402

CFG = {"scores": "run68", "arr": "c"}
# run106: NFKC 정규화했을 때 아래 ASCII 문장부호가 되는 문자만 지운다(밑줄, 기호 $ + < = > ^ ` | ~, 가운뎃점·낫표 같은 비ASCII 문장부호는 남김)
ASCII_P = set("!\"#%&'()*,-./:;?@[\]{}")


def t_np(t):
    """공백 전부 제거 + ASCII 문장부호 제거."""
    import re
    import unicodedata
    t = re.sub(r"\s+", "", t)
    return "".join(ch for ch in t if not all(x in ASCII_P for x in unicodedata.normalize("NFKC", ch)))


def t_np2(t):
    """run108: 공백 + 유니코드 범주 P인 문자 전부 제거(ASCII·비ASCII 모두). 밑줄(_)과 기호(S류: $ + < = > ^ ` | ~ 등)는 남긴다."""
    import re
    import unicodedata
    t = re.sub(r"\s+", "", t)
    keep = lambda ch: any(x == "_" or unicodedata.category(x)[0] != "P" for x in unicodedata.normalize("NFKC", ch))  # noqa: E731
    return "".join(ch for ch in t if keep(ch))


def fill_piece(p, T, rep=False):
    """원문 청크를 가운데 두고 가공 T(글자 단위)를 적용한 글자로 정확히 500자가 되도록 앞뒤 균등 채움(run103의 fill_nospace와 같은 방식).
    rep=True면 반복 구간(앞에 나온 20자 이상이 다시 나옴)을 지우고, 줄어든 만큼 앞뒤를 같은 폭으로 더 넓힌다."""
    from eval.fill import clean_ext
    from eval.v3_body import t_rep
    from eval.windows import _doc
    st = _doc()
    s, e = st["spans"][p["ci"]]
    doc = st["doc"]
    cur, left, right = T(clean_ext(doc[s:e])), T(clean_ext(doc[max(0, s - 5000):s])), T(clean_ext(doc[e:e + 5000]))

    def take(need):
        if need <= 0:
            return cur[:500] if not rep else cur
        f = min(need // 2, len(left))
        b = min(need - f, len(right))
        f = min(need - b, len(left))
        return (left[len(left) - f:] if f > 0 else "") + cur + right[:b]
    need = 500 - len(cur)
    text = take(need)
    if not rep:
        return text[:500]
    out = t_rep(text)
    while len(out) < 500 and need < len(left) + len(right):
        need += max(2, 500 - len(out))
        out = t_rep(take(need))
    over = len(out) - 500
    return out[over // 2: len(out) - (over - over // 2)] if over > 0 else out

_filled = {}


def src_of(t):
    """passage t가 나온 원문 청크 번호(같은 쪽의 청크 중 채운 본문이 같은 것)."""
    for i, c in enumerate(B.CHUNKS):
        if c["page"] != t["page"]:
            continue
        if i not in _filled:
            _filled[i] = fill("", {"text": c["text"][:500], "page": c["page"]}, "both", None, "ext")["text"]
        if _filled[i] == t["text"]:
            return i
    return None


def build(split, k, nospace, body="max"):
    if body in ("np", "npr", "np2"):
        B.K = k
        T = t_np2 if body == "np2" else t_np
        return [(key, q, it, [({"text": fill_piece({"ci": ci}, T, body == "npr"), "page": t["page"]} if (ci := src_of(t)) is not None else t) for t in t5])
                for key, q, it, t5 in B.run_config(split, CFG)]
    return _build(split, k, nospace, body)


def _build(split, k, nospace, body="max"):
    """body: "max" = 정확히 500자까지 채움(run99 방식, 기본), "run75" = run75 본문 그대로. nospace면 공백 전부 제거 본문."""
    B.K = k
    res = B.run_config(split, CFG)
    out = []
    for key, q, it, t5 in res:
        if nospace or body == "max":
            f = fill_nospace if nospace else fill_max
            t5 = [({"text": f({"ci": ci, "text": B.CHUNKS[ci]["text"][:500], "page": t["page"]}), "page": t["page"]} if (ci := src_of(t)) is not None else t) for t in t5]
        out.append((key, q, it, t5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--nospace", action="store_true")
    ap.add_argument("--body", choices=["np", "npr", "np2"], help="np2 = 공백 + 범주 P 문자 전부 제거(run108, 비교 기준 run106). np = 공백 + ASCII 문장부호 제거(run106), npr = np + 반복 구간 제거(run107). 비교 기준은 run103 설정")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--run")
    a = ap.parse_args()
    r75 = json.loads((CONTEST / "runs/run99/submission_run99.json").read_text(encoding="utf-8"))["results"]
    ref = build("contest", 20, False)
    same = all(r["contexts"] == [t["text"][:500] for t in t5] for r, (_, _, _, t5) in zip(r75, ref))
    print(f"옵션 없는 구성이 run99(기준) 제출 파일과 같은가: {same}", flush=True)
    res = build("contest", a.k, a.nospace, a.body or "max")
    out = [{"id": key, "question": q, "contexts": [t["text"][:500] for t in t5]} for key, q, _, t5 in res]
    d1 = sum(x["contexts"][0] != y["contexts"][0] for x, y in zip(out, r75))
    d5 = sum(x["contexts"] != y["contexts"] for x, y in zip(out, r75))
    kept = statistics.mean(len(normalize(c)) for r in out for c in r["contexts"])
    # 1위 청크가 달라진 문항(본문 가공과 무관하게 순위로 비교)
    o1 = sum(src_of(x[3][0]) != src_of(y[3][0]) for x, y in zip(build("contest", a.k, False, "run75"), build("contest", 20, False, "run75")))
    print(f"k={a.k}, nospace={a.nospace}: run99 대비 1위 청크가 달라진 문항 {o1}/250, 1위 본문이 다른 문항 {d1}, 5칸이 하나라도 다른 문항 {d5} | 채점에 쓰이는 평균 글자 수 {kept:.1f}", flush=True)
    if a.run:
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB)", flush=True)
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run99 (run75 순위 + 500자 채움)", "옵션": {"base 후보 수 k": a.k, "공백 전부 제거 본문": a.nospace or bool(a.body), "본문 추가 가공": a.body},
                                                   "주의": "공백을 모두 뺀 본문(run103 방식)" + (" + ASCII 문장부호 제거" if a.body else "") + (" + 반복 구간 제거" if a.body == "npr" else "") if (a.nospace or a.body) else "리더보드 확인용",
                                                   "명령": "python -m eval.v3_r75 " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
    if a.synth:
        ranges = load_clause_ranges()
        rank = lambda rs: {k: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None) for k, _, it, t5 in rs}  # noqa: E731
        old = rank(build("synth", 20, False, "np")) if a.body == "np2" else rank(build("synth", 20, bool(a.body)))
        new = rank(build("synth", a.k, a.nospace, a.body or "max"))
        if a.body:
            print("(아래 비교 기준은 " + ("run106 설정" if a.body == "np2" else "run103 설정 = run99 순위 + 공백 전부 제거") + ")")
        n = len(old)
        m = lambda r: (sum(v == 1 for v in r.values()) / n, sum(v is not None for v in r.values()) / n, sum(1 / v if v else 0 for v in r.values()) / n)  # noqa: E731
        fix, brk = sum(new[k] == 1 and old[k] != 1 for k in old), sum(old[k] == 1 and new[k] != 1 for k in old)
        print(f"synth {n}문항(참고): run99 설정 Hit@1 {m(old)[0]:.3f} / Hit@5 {m(old)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → Hit@1 {m(new)[0]:.3f} / Hit@5 {m(new)[1]:.3f} / MRR@5 {m(new)[2]:.4f} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}")


if __name__ == "__main__":
    main()
