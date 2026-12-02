"""문장 단위 점수로 1·2위 가리기. 기준 순위 = run99 설정(전체 청크 nano + 상위 20개 base + 배치 c), 본문 = run106 방식(공백·ASCII 문장부호 제거).
대상 후보: 문항마다 nano 1위, base 1위, 기준의 최종 2위 청크. 각 청크(확장 정리한 500자)를 문장으로 나누고(문장이 150자를 넘으면 150자 창·50자 겹침),
nano와 base로 (질문, 위계 접두어 + 문장)을 채점해 후보마다 최고 문장 점수를 구한다. 표준화 = 문항·모델별로 그 문항의 모든 문장 점수의 평균·표준편차.
  S1  nano 1위 ≠ base 1위인 문항만: 최종 1위·2위(= 두 모델의 1위) 중 두 모델의 최고 문장 점수(표준화) 합이 큰 쪽을 1위로.
  S2  S1 + 둘이 같지만 배치 c가 채택한 모델의 표준화한 1·2위 점수 차가 작은 문항(synth 하위 20% 문턱값)에서도 1위·2위 중 합이 큰 쪽을 1위로.
바꾸는 문항은 1위와 2위만 맞바꾼다. 점수는 runs/v2/sent_<모델>_<split>.json에 저장. seed 42, API 없음.
사용: python -m eval.v3_sent [--rule s1|s2 --run run109]
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.v3_r75 import fill_piece, src_of, t_np  # noqa: E402
from eval.v3_tri import five, prep  # noqa: E402

MODELS = {"nano": ("nlpai-lab/KURE-Reranker-nano", 512, False), "base": ("nlpai-lab/KURE-Reranker-base", 600, True)}
END = re.compile(r"(?<=[.!?。])\s+|\n+")


def sentences(ci):
    """청크를 문장으로. 15자 미만 조각은 다음 조각에 붙이고, 150자를 넘는 조각(표·목록)은 150자 창(50자 겹침)으로 나눈다."""
    text = clean_ext(B.CHUNKS[ci]["text"][:500]).strip()
    parts, buf = [], ""
    for p in END.split(text):
        buf = (buf + " " + p).strip() if buf else p.strip()
        if len(buf) >= 15:
            parts.append(buf)
            buf = ""
    if buf:
        if parts:
            parts[-1] += " " + buf
        else:
            parts.append(buf)
    out = []
    for p in parts:
        if len(p) <= 150:
            out.append(p)
        else:
            out += [p[i:i + 150] for i in range(0, max(1, len(p) - 50), 100)]
    return out or [text]


def score_all(split, jobs):
    """jobs [(키, 질문, ci)] → {모델: {"키|ci": [문장 점수...]}}"""
    res = {}
    for m, (name, mx, half) in MODELS.items():
        f = B.V2 / f"sent_{m}_{split}.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs) if f"{k}|{ci}" not in s]
        if todo:
            import torch
            from sentence_transformers import CrossEncoder
            torch.manual_seed(42)
            ce = CrossEncoder(name, device="cuda", max_length=mx, **({"model_kwargs": {"torch_dtype": torch.float16}} if half else {}))
            pairs, idx = [], []
            for k, q, ci in todo:
                ss = sentences(ci)
                idx.append((f"{k}|{ci}", len(ss)))
                pairs += [(q, _prefix(B.META[ci], "path") + x) for x in ss]
            t0 = time.time()
            sc = [float(x) for x in ce.predict(pairs, batch_size=16 if m == "nano" else 4, show_progress_bar=False)]
            print(f"[{m}] 문장 {len(pairs)}개 채점 ({split}, 청크 {len(todo)}개, {time.time() - t0:.0f}초)", flush=True)
            p = 0
            for key, n in idx:
                s[key] = sc[p:p + n]
                p += n
            f.write_text(json.dumps(s), encoding="utf-8")
            del ce
            torch.cuda.empty_cache()
        res[m] = s
    return res


def collect(split):
    """문항별 기준 구성과 후보."""
    R = []
    for key, q, it, rows, top, bsc in prep(split):
        b_order = B.by_score(q, top, bsc)
        t5 = five(q, rows, B.arrange_c(q, top, bsc))
        src = [src_of(t) for t in t5]
        gn, gb = B.zgap([p["score"] for p in top]), B.zgap(bsc)
        R.append(dict(key=key, q=q, it=it, t5=t5, src=src, n1=top[0]["ci"], b1=b_order[0]["ci"], gap=max(gn, gb)))
    return R


def decide(R, S, rule, thr):
    """문항별로 1·2위를 맞바꿀지. 반환 {키: True/False}, 그리고 진단용 합 점수."""
    out = {}
    for r in R:
        a, b = r["src"][0], r["src"][1]
        differ = r["n1"] != r["b1"]
        ok = a is not None and b is not None and a != b
        if differ:
            ok = ok and {a, b} == {r["n1"], r["b1"]}  # 2위가 중복 교체로 다른 후보가 된 문항은 건드리지 않는다
        cond = ok and (differ or (rule == "s2" and r["gap"] < thr))
        if not cond:
            out[r["key"]] = False
            continue
        tot = {a: 0.0, b: 0.0}
        for m in MODELS:
            cands = {c: S[m][f"{r['key']}|{c}"] for c in {a, b, r["n1"], r["b1"]}}
            allv = [x for v in cands.values() for x in v]
            mu, sd = statistics.mean(allv), (statistics.pstdev(allv) or 1.0)
            for c in (a, b):
                tot[c] += (max(cands[c]) - mu) / sd
        out[r["key"]] = tot[b] > tot[a]
    return out


def jobs_of(R):
    return [(r["key"], r["q"], c) for r in R for c in {r["n1"], r["b1"], r["src"][0], r["src"][1]} if c is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["s1", "s2"])
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    R = collect("synth")
    S = score_all("synth", jobs_of(R))
    thr = sorted(r["gap"] for r in R)[int(len(R) * 0.2)]
    body = {}

    def np_body(ci, t):
        if ci is None:
            return t
        if ci not in body:
            body[ci] = fill_piece({"ci": ci}, t_np)
        return {"text": body[ci], "page": t["page"]}
    rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
    n = len(R)
    m3 = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    for r in R:
        r["b5"] = [np_body(ci, t) for ci, t in zip(r["src"], r["t5"])]
    base = {r["key"]: rank(r["it"], r["b5"]) for r in R}
    ns = statistics.mean(len(sentences(c)) for _, _, c in jobs_of(R))
    print(f"synth {n}문항, 기준(run99 순위 + run106 본문): Hit@1 {m3(base)[0]:.3f} / Hit@5 {m3(base)[1]:.3f} / MRR@5 {m3(base)[2]:.4f} | 청크당 문장(창) 평균 {ns:.1f}개 | S2 문턱값(하위 20%) {thr:.3f}")
    passed = {}
    for rule in ("s1", "s2"):
        sw = decide(R, S, rule, thr)
        new = {r["key"]: rank(r["it"], ([r["b5"][1], r["b5"][0]] + r["b5"][2:]) if sw[r["key"]] else r["b5"]) for r in R}
        fix = sum(new[k] == 1 and base[k] != 1 for k in base)
        brk = sum(base[k] == 1 and new[k] != 1 for k in base)
        # 한쪽만 정답인 문항(nano 1위 ≠ base 1위, 최종 1·2위 = 두 모델의 1위, 둘 중 하나만 정답)
        one = c_right = s_right = 0
        for r in R:
            if r["n1"] != r["b1"] and r["src"][0] is not None and r["src"][1] is not None and {r["src"][0], r["src"][1]} == {r["n1"], r["b1"]}:
                o1, o2 = passage_ok(r["it"], r["b5"][0], ranges), passage_ok(r["it"], r["b5"][1], ranges)
                if o1 != o2:
                    one += 1
                    c_right += o1
                    s_right += (o2 if sw[r["key"]] else o1)
        ok = fix >= 2 * brk and fix - brk >= 3
        passed[rule] = ok
        print(f"{rule.upper()}: 맞바꾼 문항 {sum(sw.values())} | 한쪽만 정답인 {one}문항에서 맞는 쪽: 문장 점수 {s_right} vs 배치 c {c_right} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}"
              f" | Hit@1 {m3(new)[0]:.3f} / Hit@5 {m3(new)[1]:.3f} / MRR@5 {m3(new)[2]:.4f} | {'기준 충족' if ok else '기각'}", flush=True)
    C = collect("contest")
    SC = score_all("contest", jobs_of(C))
    for rule in ("s1", "s2"):
        sw = decide(C, SC, rule, thr)
        print(f"대회 질문 250개, {rule.upper()}: 1위가 바뀌는 문항 {sum(sw.values())} (nano 1위 ≠ base 1위인 문항 {sum(r['n1'] != r['b1'] for r in C)})", flush=True)
        if a.run and a.rule == rule:
            from eval.make_run01 import check_format
            r106 = json.loads((CONTEST / "runs/run106/submission_run106.json").read_text(encoding="utf-8"))["results"]
            out = []
            for r, ref in zip(C, r106):
                assert r["key"] == ref["id"]
                c = ref["contexts"]
                out.append({"id": ref["id"], "question": ref["question"], "contexts": ([c[1], c[0]] + c[2:]) if sw[r["key"]] else list(c)})
            d = CONTEST / "runs" / a.run
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"submission_{a.run}.json"
            assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
            path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
            errs, size = check_format(path)
            print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run106과 다른 문항 {sum(x['contexts'] != y['contexts'] for x, y in zip(out, r106))}")
            (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run106", "변경": f"문장 단위 점수 규칙 {rule.upper()}로 1·2위 맞바꿈", "명령": "python -m eval.v3_sent " + " ".join(sys.argv[1:]),
                                                       "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
            if not errs:
                (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
