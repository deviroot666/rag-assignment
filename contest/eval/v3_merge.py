"""가설 1: 겹치는 1·2위를 한 창으로 합치기(GPU·API 불필요). 기준 = run113(run99 순위 + run106 본문 + 5위 칸 안전망).
문항마다 1위 청크 A와 2위 청크 B(채움 전 청크 본체)의 위치를 가공 본문 T(정리한 원문에서 공백·ASCII 문장부호를 뺀 글자열) 위에서 구한다.
A와 B가 겹치거나 붙어 있고 합친 연속 구간이 500자 이하이면: 1위 = 합친 구간을 가운데 둔 500자 창, 2위 = 기존 3위, 3위 = 기존 4위, 4위 = 후보 순위상 다음 청크, 5위 = 그대로.
사용: python -m eval.v3_merge [--min-keep 0.95] [--run run120]"""
import argparse
import json
import statistics
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import v3_pathfix as PF
from eval.evaluate import load_clause_ranges, passage_ok
from eval.fill import clean_ext
from eval.v3_overlap import T, inter, locate
from eval.v3_r75 import t_np

PF.BODY["mode"] = "np"
GAP = 5  # 붙어 있다고 보는 간격(가공 글자 수)
ap = argparse.ArgumentParser()
ap.add_argument("--min-keep", type=float, default=0.0, help="새 1위 창이 기존 1위 창 글자를 이 비율 이상 담는 문항만 합친다")
ap.add_argument("--run")
a = ap.parse_args()
ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731


def core(ci):
    own = t_np(clean_ext(B.CHUNKS[ci]["text"][:500]))
    p = locate(own, ci)
    return (p, p + len(own)) if p is not None else None


def rows(split):
    out = []
    for key, q, it, rws, top, bsc in PF.prep(split, False):
        order = B.arrange_c(q, top, bsc)
        bod = [PF.np_body(t) for t in PF.five(q, rws, order, None)]
        b5, src = [b for b, _ in bod], [c for _, c in bod]
        rec = dict(key=key, q=q, it=it, b5=b5, src=src, differ=top[0]["ci"] != B.by_score(q, top, bsc)[0]["ci"], new=None, keep=None)
        A, Bc = src[0], src[1]
        if A is not None and Bc is not None:
            ca, cb = core(A), core(Bc)
            if ca and cb and max(ca[0], cb[0]) - min(ca[1], cb[1]) <= GAP and max(ca[1], cb[1]) - min(ca[0], cb[0]) <= 500:
                s, e = min(ca[0], cb[0]), max(ca[1], cb[1])
                pad = 500 - (e - s)
                ws = max(0, min(s - pad // 2, len(T) - 500))
                old = locate(b5[0]["text"], A)
                keep = inter((ws, ws + 500), (old, old + 500)) / 500 if old is not None else 0.0
                nxt = next((p for p in order if p["ci"] not in src), None)
                if keep >= a.min_keep and nxt is not None and src[2] is not None and src[3] is not None:
                    rec["keep"] = keep
                    rec["new"] = [{"text": T[ws:ws + 500], "page": b5[0]["page"]}, b5[2], b5[3], {"text": PF.body_text(nxt["ci"]), "page": nxt["page"]}, b5[4]]
        out.append(rec)
    return out


S, C = rows("synth"), rows("contest")
mc = [r for r in C if r["new"]]
ms = [r for r in S if r["new"]]
print(f"합치는 문항: 대회 {len(mc)}/250 (그중 두 모델 1위가 갈린 문항 {sum(r['differ'] for r in mc)}), synth {len(ms)}/242 (갈린 문항 {sum(r['differ'] for r in ms)})"
      + (f" | 조건: 새 1위 창이 기존 1위 창의 {a.min_keep:.0%} 이상을 담는 문항만" if a.min_keep else ""))
if mc:
    k = sorted(r["keep"] for r in mc)
    print(f"  대회: 새 1위 칸이 기존 1위 칸 글자를 담는 비율 — 최소 {k[0]:.0%} / 중앙 {statistics.median(k):.0%} / 최대 {k[-1]:.0%} | 95% 이상 {sum(x >= 0.95 for x in k)}, 80~95% {sum(0.8 <= x < 0.95 for x in k)}, 80% 미만 {sum(x < 0.8 for x in k)}")
old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
new = {r["key"]: rank(r["it"], r["new"] or r["b5"]) for r in S}
n = len(S)
m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
fix = sum(new[k] == 1 and old[k] != 1 for k in old)
brk = sum(old[k] == 1 and new[k] != 1 for k in old)
print(f"synth(run106 본문 설정 대비): 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {m(old)[0]:.3f} → {m(new)[0]:.3f} / Hit@5 {m(old)[1]:.3f} → {m(new)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → {m(new)[2]:.4f}"
      f" | 순위 오름 {sum((new[k] or 9) < (old[k] or 9) for k in old)} / 내림 {sum((new[k] or 9) > (old[k] or 9) for k in old)} | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음"))
if a.run:
    if not (brk == 0 and fix >= 1):
        print("채택 기준(깸 0, 고침 1 이상) 미달 → 파일을 만들지 않는다.")
    else:
        from eval.make_run01 import check_format
        r113 = json.loads((CONTEST / "runs/run113/submission_run113.json").read_text(encoding="utf-8"))["results"]
        out = []
        for r, ref in zip(C, r113):
            assert r["key"] == ref["id"] and ref["contexts"][:4] == [b["text"] for b in r["b5"][:4]]
            out.append({"id": ref["id"], "question": ref["question"], "contexts": ([b["text"] for b in r["new"][:4]] + [ref["contexts"][4]]) if r["new"] else list(ref["contexts"])})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run113과 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r113))}")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run113", "변경": "겹치거나 붙은 1·2위 청크를 한 창으로 합침", "명령": "python -m eval.v3_merge " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
