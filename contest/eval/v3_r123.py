"""가설 A: run113의 5위 칸 안전망(17문항)을 2위 칸으로 올린다. 그 문항에서 1위 그대로, 2위 = 안전망 passage, 3~5위 = 기존 2~4위. 나머지 문항은 run113과 같다.
안전망 = (1) 특약 제한이 걸렸는데 '제한 없이 본 nano 1위'가 5칸에 없으면 그것, (2) 1위 청크가 docling → pymupdf4llm 포함률 0.9 미만 17쪽에 있으면 같은 구역의 docling 텍스트(run106과 같은 정리).
GPU·API 없음. 사용: python -m eval.v3_r123 --run run123"""
import argparse
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import v3_pathfix as PF
PF.BODY["mode"] = "np"
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.fill import clean_ext
from eval.judge import bigrams
from eval.v3_r75 import t_np
from eval.v3_wide import collect

LOW = [11, 16, 25, 27, 29, 78, 81, 113, 149, 181, 194, 195, 196, 216, 217, 218, 231]
dl = json.loads((HERE / "docling_pages.json").read_text(encoding="utf-8"))


def docling_window(ci):
    page = int(B.CHUNKS[ci]["page"])
    T = "".join(t_np(clean_ext(dl.get(str(p), ""))) for p in (page - 1, page, page + 1))
    own = bigrams(t_np(clean_ext(B.CHUNKS[ci]["text"][:500])))
    tot = sum(own.values()) or 1
    best, at = -1.0, 0
    for s in range(0, max(1, len(T) - 500), 10):
        w = bigrams(T[s:s + 500])
        c = sum(min(n, w[k]) for k, n in own.items()) / tot
        if c > best:
            best, at = c, s
    return T[at:at + 500]


def net(r):
    """안전망 passage 본문(없으면 None). run113과 같은 규칙."""
    out = None
    if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in LOW:
        t = docling_window(r["src"][0])
        if len(t) >= 100:
            out = t
    if detect_fuzzy(r["q"]):
        free1 = max(r["rows"], key=lambda p: p["score"])
        if free1["ci"] not in r["src"]:
            out = PF.body_text(free1["ci"])
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--run")
a = ap.parse_args()
ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
S = collect("synth")
r106, r113s, r123s, n_net = {}, {}, {}, 0
for r in S:
    x = net(r)
    b = r["b5"]
    r106[r["key"]] = rank(r["it"], b)
    if x is None:
        r113s[r["key"]] = r123s[r["key"]] = r106[r["key"]]
        continue
    n_net += 1
    p = {"text": x, "page": b[0]["page"]}  # 쪽은 1위와 같은 구역(특약 판정용)
    r113s[r["key"]] = rank(r["it"], b[:4] + [p])
    r123s[r["key"]] = rank(r["it"], [b[0], p, b[1], b[2], b[3]])
n = len(S)
m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
print(f"synth {n}문항 중 안전망 대상 {n_net}문항 | run106 설정 MRR@5 {m(r106)[2]:.4f} / Hit@5 {m(r106)[1]:.3f} → run113 방식(5위 칸) {m(r113s)[2]:.4f} / {m(r113s)[1]:.3f} → run123 방식(2위 칸) {m(r123s)[2]:.4f} / {m(r123s)[1]:.3f}")
print(f"  run113 방식 대비 run123 방식: 1위 고침 {sum(r123s[k] == 1 and r113s[k] != 1 for k in r113s)} / 깸 {sum(r113s[k] == 1 and r123s[k] != 1 for k in r113s)} | 순위 오름 {sum((r123s[k] or 9) < (r113s[k] or 9) for k in r113s)} / 내림 {sum((r123s[k] or 9) > (r113s[k] or 9) for k in r113s)}"
      " | 바뀐 문항: " + (", ".join(f"{k} {r113s[k]}→{r123s[k]}" for k in r113s if r113s[k] != r123s[k]) or "없음"))
if a.run:
    from eval.make_run01 import check_format
    g = lambda x: json.loads((CONTEST / f"runs/{x}/submission_{x}.json").read_text(encoding="utf-8"))["results"]  # noqa: E731
    f106, f113 = g("run106"), g("run113")
    out, tgt = [], []
    for x, y in zip(f106, f113):
        c = list(y["contexts"])
        if x["contexts"][4] != y["contexts"][4]:  # run113이 5위 칸을 바꾼 문항
            assert x["contexts"][:4] == y["contexts"][:4]
            c = [c[0], c[4], c[1], c[2], c[3]]
            tgt.append(y["id"])
        out.append({"id": y["id"], "question": y["question"], "contexts": c})
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{a.run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    same = sum(x["contexts"] == y["contexts"] for x, y in zip(out, f113))
    first = sum(x["contexts"][0] == y["contexts"][0] for x, y in zip(out, f113))
    print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(out)}문항, 문항당 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])})"
          f" | 대상 {len(tgt)}문항: {', '.join(tgt)} | run113과 완전히 같은 문항 {same} | 1위 칸이 run113과 같은 문항 {first}/250")
    (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run113", "변경": "5위 칸 안전망 17문항을 2위 칸으로 올림(3~5위 = 기존 2~4위)", "명령": "python -m eval.v3_r123 --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
