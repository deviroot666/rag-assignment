"""겹침 줄이기(순위는 run106 그대로, 1위 passage는 그대로). run106 본문은 '정리한 원문에서 공백·ASCII 문장부호를 뺀 글자열 T'의 연속 500자 창이다.
2~5위 창이 위 순위 창과 100자를 넘게 겹치면, 겹치지 않는 방향으로 창을 밀어 겹침을 100자로 줄인다. 단 자기 원문 청크(가공한 글자열)는 창 안에 남긴다.
API·GPU 없음. 사용: python -m eval.v3_overlap [--run run111]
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
from eval.fill import clean_ext  # noqa: E402
from eval.v3_pathfix import build  # noqa: E402
from eval.v3_r75 import t_np  # noqa: E402
from eval.windows import _doc  # noqa: E402

LIMIT = 100
_st = _doc()
T = t_np(clean_ext(_st["doc"]))
RATIO = len(T) / len(_st["doc"])


def locate(text, ci):
    """T 안에서 text의 위치(같은 문구가 여러 곳이면 청크 위치에 가장 가까운 것)."""
    guess = _st["spans"][ci][0] * RATIO
    best, p = None, T.find(text)
    while p != -1:
        if best is None or abs(p - guess) < abs(best - guess):
            best = p
        p = T.find(text, p + 1)
    return best


def inter(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def shift(wins, cores):
    """wins: 창 [(s, e)] 순위 순. cores: 자기 청크 구간. 2~5위를 밀어 위 순위와의 겹침을 LIMIT 이하로."""
    out = [wins[0]]
    for i in range(1, len(wins)):
        s, e = wins[i]
        for _ in range(4):
            over = [(inter((s, e), w), w) for w in out if inter((s, e), w) > LIMIT]
            if not over:
                break
            ov, w = max(over)
            d = ov - LIMIT
            ns = s - d if (s + e) / 2 < (w[0] + w[1]) / 2 else s + d
            if cores[i] is not None:  # 자기 청크는 창 안에 남긴다
                ns = min(ns, cores[i][0]) if cores[i][1] - cores[i][0] <= 500 else ns
                ns = max(ns, cores[i][1] - 500) if cores[i][1] - cores[i][0] <= 500 else ns
            ns = max(0, min(ns, len(T) - 500))
            if ns == s:
                break
            s, e = ns, ns + 500
        out.append((s, e))
    return out


def run(split):
    rows = []
    for r in build(split, False):
        wins, cores = [], []
        for b, ci in zip(r["b5"], r["src"]):
            p = locate(b["text"], ci) if ci is not None else None
            wins.append((p, p + len(b["text"])) if p is not None else None)
            if ci is not None and p is not None:
                own = t_np(clean_ext(B.CHUNKS[ci]["text"][:500]))
                k = b["text"].find(own[:40])
                cores.append((p + k, p + k + len(own)) if k >= 0 else None)
            else:
                cores.append(None)
        rows.append((r, wins, cores))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    res = {}
    for split in ("synth", "contest"):
        rows = run(split)
        ov_old, ov_new, moved, out = [], [], 0, []
        for r, wins, cores in rows:
            if any(w is None for w in wins):
                out.append((r, r["b5"]))
                continue
            new = shift(wins, cores)
            for i in range(1, 5):
                ov_old.append(max(inter(wins[i], w) for w in wins[:i]))
                ov_new.append(max(inter(new[i], w) for w in new[:i]))
                moved += new[i] != wins[i]
            out.append((r, [{"text": T[s:e], "page": b["page"]} for (s, e), b in zip(new, r["b5"])]))
        print(f"[{split}] 2~5위 passage가 위 순위 passage 하나와 겹치는 글자 수(가공 글자 기준, 최대값) 평균 {statistics.mean(ov_old):.1f}자, 100자 넘게 겹치는 passage {sum(x > LIMIT for x in ov_old)}/{len(ov_old)}"
              f" → 밀어낸 뒤 평균 {statistics.mean(ov_new):.1f}자, 100자 초과 {sum(x > LIMIT for x in ov_new)} (창을 옮긴 passage {moved})", flush=True)
        res[split] = out
    old = {r["key"]: rank(r["it"], r["b5"]) for r, _ in res["synth"]}
    new = {r["key"]: rank(r["it"], b) for r, b in res["synth"]}
    n = len(old)
    m3 = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    up = sum((new[k] or 9) < (old[k] or 9) for k in old)
    down = sum((new[k] or 9) > (old[k] or 9) for k in old)
    print(f"synth: Hit@1 {m3(old)[0]:.3f} → {m3(new)[0]:.3f} / Hit@5 {m3(old)[1]:.3f} → {m3(new)[1]:.3f} / MRR@5 {m3(old)[2]:.4f} → {m3(new)[2]:.4f} | 순위 오름 {up} / 내림 {down}"
          f" | 5위 밖→안 {sum(old[k] is None and new[k] is not None for k in old)} / 안→밖 {sum(old[k] is not None and new[k] is None for k in old)} | 바뀐 문항: "
          + (", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음"))
    if a.run and down == 0:
        from eval.make_run01 import check_format
        out = [{"id": r["key"], "question": r["q"], "contexts": [b["text"][:500] for b in bs]} for r, bs in res["contest"]]
        r106 = json.loads((CONTEST / "runs/run106/submission_run106.json").read_text(encoding="utf-8"))["results"]
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run106과 1위 본문이 다른 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r106))}, 2~5위 본문이 다른 passage {sum(a_ != b_ for x, y in zip(out, r106) for a_, b_ in zip(x['contexts'][1:], y['contexts'][1:]))}/1000")
        (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run106", "변경": "2~5위 창이 위 순위 창과 100자 넘게 겹치면 겹치지 않는 방향으로 밀어 100자로 줄임(1위는 그대로)", "명령": "python -m eval.v3_overlap --run " + a.run, "seed": 42, "API": "사용 안 함"},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())
    elif a.run:
        print("synth에서 순위가 내린 문항이 있어 파일을 만들지 않았다.")


if __name__ == "__main__":
    main()
