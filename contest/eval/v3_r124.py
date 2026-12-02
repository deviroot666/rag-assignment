"""run124: '특약 이름 제한 때문에 5칸에서 빠졌던, 제한 없이 본 nano 1위'가 있는 문항은 그 passage를 1위 칸에 두고 기존 1위를 2위로 내린다(run123에서는 2위 칸에 있던 것).
나머지 문항은 run123과 같다. 문항 번호는 쓰지 않고 규칙으로 고른다. 이 규칙의 채택 여부는 synth가 아니라 리더보드로 확인한 것이다(보고 시 그렇게 적을 것).
GPU·API 없음. 사용: python -m eval.v3_r124 --run run124"""
import argparse
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval import v3_pathfix as PF
PF.BODY["mode"] = "np"
from eval.clause_filter import detect_fuzzy
from eval.evaluate import load_clause_ranges, passage_ok
from eval.v3_wide import collect


def free1(r):
    """규칙에 해당하면 '제한 없이 본 nano 1위' 청크, 아니면 None."""
    if not detect_fuzzy(r["q"]):
        return None
    p = max(r["rows"], key=lambda x: x["score"])
    return None if p["ci"] in r["src"] else p


ap = argparse.ArgumentParser()
ap.add_argument("--run")
a = ap.parse_args()
ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
S = collect("synth")
hit = [(r, free1(r)) for r in S if free1(r)]
print(f"synth 242문항 중 규칙에 해당하는 문항 {len(hit)}개")
fix = brk = 0
for r, p in hit:
    b = r["b5"]
    net = {"text": PF.body_text(p["ci"]), "page": p["page"]}
    old = rank(r["it"], [b[0], net, b[1], b[2], b[3]])   # run123 방식(2위 칸)
    new = rank(r["it"], [net, b[0], b[1], b[2], b[3]])   # run124 방식(1위 칸)
    fix += new == 1 and old != 1
    brk += old == 1 and new != 1
    print(f"  {r['key']}: 정답 순위 {old} → {new} | 정답 쪽 {r['it']['page']}, 제한 없는 nano 1위 청크 {p['page']}쪽, 지정 특약 {r['it'].get('special_clause') or '없음'}")
print(f"  synth: 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} (run123 방식 대비)")
C = collect("contest")
tgt = {r["key"]: PF.body_text(free1(r)["ci"]) for r in C if free1(r)}
print(f"대회 250문항 중 규칙에 해당하는 문항 {len(tgt)}개: {', '.join(tgt)}")
if a.run:
    from eval.make_run01 import check_format
    r123 = json.loads((CONTEST / "runs/run123/submission_run123.json").read_text(encoding="utf-8"))["results"]
    out = []
    for x in r123:
        c = list(x["contexts"])
        if x["id"] in tgt:
            assert c[1] == tgt[x["id"]], "run123의 2위 칸이 '제한 없는 nano 1위'가 아니다"
            c = [c[1], c[0]] + c[2:]
        out.append({"id": x["id"], "question": x["question"], "contexts": c})
    d = CONTEST / "runs" / a.run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{a.run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB, {len(out)}문항, 칸 수 {set(len(x['contexts']) for x in out)}, 최대 길이 {max(len(c) for x in out for c in x['contexts'])})"
          f" | run123과 완전히 같은 문항 {sum(x['contexts'] == y['contexts'] for x, y in zip(out, r123))}/250")
    (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run123", "변경": "특약 제한으로 5칸에서 빠졌던 '제한 없이 본 nano 1위'를 1위 칸으로(기존 1위는 2위)", "주의": "채택 여부를 리더보드로 확인한 규칙",
                                               "명령": "python -m eval.v3_r124 --run " + a.run, "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
