"""특약 미지정 질문의 특약 혼동 개선 실험 (재순위 점수 캐시로 오프라인 채점, 모델 호출 없음).
기준은 run20 캐시(후보 50개 + KURE 재순위 점수, 접두어 포함). 질문에 특약이 감지되지 않았을 때만 아래 보정을 건다.
  prior δ : 특약 구획 후보의 표준화 점수에서 δ를 뺀다 (같은 조문이 보통약관·특약에 반복되므로 보통약관을 기본으로 둠)
  vote  λ : 상위 K개 후보의 softmax(z/T) 질량을 구획별로 모아, 후보 점수에 λ * (그 후보 구획의 질량)을 더한다 (구획 다수결)
구획 정보는 policy.pdf 구조(clause_map.json)에서만 쓴다. 질문별 사전 없음.
사용: python eval/clause_prior_exp.py [--src run20]
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval.clause_acc import load_sections, section_of  # noqa: E402
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

SECS = load_sections()
KIND = {n: k for n, k, _, _ in SECS}


def standardize(r):
    raw = [p["score"] for p in r]
    m = sum(raw) / len(raw)
    sd = (sum((x - m) ** 2 for x in raw) / len(raw)) ** 0.5 or 1.0
    return [(x - m) / sd for x in raw]


def adjust(question, r, delta, lam, topk=10, temp=1.0):
    z = standardize(r)
    if detect_fuzzy(question):  # 특약이 감지된 질문은 기존 처리(run15 방식)에 맡긴다
        return [{**p, "score": s} for p, s in zip(r, z)]
    secs = [section_of(p["page"], SECS) for p in r]
    if lam:
        top = sorted(range(len(r)), key=lambda i: -z[i])[:topk]
        den = sum(math.exp(z[i] / temp) for i in top)
        mass = {}
        for i in top:
            mass[secs[i]] = mass.get(secs[i], 0.0) + math.exp(z[i] / temp) / den
        z = [s + lam * mass.get(secs[i], 0.0) for i, s in enumerate(z)]
    if delta:
        z = [s - (delta if KIND.get(secs[i]) == "special" else 0.0) for i, s in enumerate(z)]
    return [{**p, "score": s} for p, s in zip(r, z)]


def run(data, items_by_set, ranges, delta, lam):
    """세트별 (MRR@5, Hit@1, Hit@5, 미지정 질문 Sec@1, 미지정 Foreign@5, 미지정 n)."""
    out = {}
    for name, items in items_by_set.items():
        ret, s1, fo, n = [], 0, 0.0, 0
        for it, r in zip(items, data[name]):
            row = rerank_filtered(it["question"], adjust(it["question"], r, delta, lam), len(r), detector=detect_fuzzy)
            ret.append(row)
            if not it.get("special_clause") and it.get("page") is not None:
                gold = section_of(it["page"], SECS)
                got = [section_of(p["page"], SECS) for p in row]
                s1 += got[0] == gold
                fo += sum(1 for g in got if g != gold and KIND.get(g) == "special") / len(got)
                n += 1
        m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
        out[name] = (m["MRR@5"], m["Hit@1"], m["Hit@5"], s1 / n if n else 0.0, fo / n if n else 0.0, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run20")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0, 0.25, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.5, 1.0, 2.0, 3.0])
    a = ap.parse_args()
    data = json.loads((HERE.parent / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    items_by_set = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}
    names = list(SETS)
    print(f"src={a.src} | 세트별 MRR@5 ... | 평균 MRR@5 | 미지정 Sec@1 / Foreign@5 (세트 평균, 질문수 가중)")
    print("세트 순서:", names)
    for lam in a.lams:
        for delta in a.deltas:
            res = run(data, items_by_set, ranges, delta, lam)
            mrr = [res[n][0] for n in names]
            tot = sum(res[n][5] for n in names)
            s1 = sum(res[n][3] * res[n][5] for n in names) / tot
            fo = sum(res[n][4] * res[n][5] for n in names) / tot
            print(f"λ={lam:<4} δ={delta:<4} MRR " + " ".join(f"{x:.4f}" for x in mrr)
                  + f" | 평균 {sum(mrr) / len(mrr):.4f} | Sec@1 {s1:.3f} Foreign@5 {fo:.3f}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
