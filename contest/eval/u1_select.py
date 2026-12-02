"""run80·81 U1: nano와 base의 1위가 다른 문항에서 '어느 모델을 믿을지'를 학습한다(CPU, 저장된 점수만, API 없음).
- 대상: 두 모델의 1위 청크가 다른 문항. 라벨: base 쪽만 정답이면 1, nano 쪽만 정답이면 0(둘 다 정답·둘 다 오답 문항은 학습에서 뺀다).
- 특징: 각 모델의 표준화한 1·2위 점수 차이, 각 모델 1위의 표준화 점수, 상대 모델 1위가 내 순위에서 몇 위인지, 두 후보의 임베딩 순위, 두 후보가 이웃 청크인지, 특약 감지 여부.
- 모델: 표준화 + 로지스틱 회귀(C=1.0). 개발셋(바텀업·탑다운·탑다운2·synth)으로 질문 단위 5-fold 교차 검증(시드 20개 평균). 홀드아웃은 채택될 때 마지막에 한 번만.
- 채택 기준: 교차 검증 Hit@1이 규칙 c보다 0.005 이상 높을 때만. 아니면 c 유지.
고른 모델의 1위를 1위로, 다른 모델의 1위를 2위로 두는 것은 배치 a/b와 같다(t1_t2.arrange).
사용: python -m eval.u1_select [--src run54 --run run80]   (채택됐을 때만 제출 파일을 만든다)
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
from eval.base_rerank import OUT, contest_top, self_top  # noqa: E402
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.select5 import select5  # noqa: E402
from eval.t1_t2 import arrange, zgap  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
FEATS = ["nano 1·2위 차이(z)", "base 1·2위 차이(z)", "nano 1위 점수(z)", "base 1위 점수(z)", "base 1위의 nano 순위", "nano 1위의 base 순위",
         "nano 1위 임베딩 순위(log)", "base 1위 임베딩 순위(log)", "두 후보가 이웃 청크", "특약 감지"]


def zs(scores):
    m = statistics.mean(scores)
    sd = statistics.pstdev(scores) or 1.0
    return [(x - m) / sd for x in scores]


def features(q, top, base_sc, emb_key):
    """top: nano 순서 후보(행에 ci, score, 임베딩 순위), base_sc: 같은 순서의 base 점수. 1위가 같으면 None."""
    import math
    n = len(top)
    rows = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(top, base_sc)]
    b_order = rerank_filtered(q, rows, n, k=n, detector=detect_fuzzy)
    key = lambda p: (p["text"], p["page"])  # noqa: E731
    idx = {key(p): j for j, p in enumerate(top)}
    b1 = idx[key(b_order[0])]
    if b1 == 0:
        return None
    zn, zb = zs([p["score"] for p in top]), zs(base_sc)
    n1_in_b = next(j for j, p in enumerate(b_order) if key(p) == key(top[0])) + 1
    return [zgap([p["score"] for p in top]), zgap(base_sc), max(zn), max(zb), b1 + 1, n1_in_b,
            math.log(top[0][emb_key]), math.log(top[b1][emb_key]), float(abs(top[0]["ci"] - top[b1]["ci"]) == 1), float(bool(detect_fuzzy(q)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--run", default="run80")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="채택 기준과 무관하게 파일 생성(실험용)")
    a = ap.parse_args()
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ranges = load_clause_ranges()
    store = json.loads((OUT / "base_scores_self.json").read_text(encoding="utf-8"))
    Q = []
    for name, qi, it, top in self_top(a.k):
        sc = [store[f"{name}|{qi}|{p['ci']}"] for p in top]
        emb = min(top, key=lambda p: p["emb_rank"])
        e1 = {"text": emb["text"], "page": emb["page"]}
        r = {}
        for m in ("a", "b", "c"):
            t5 = select5(it["question"], arrange(it["question"], top, sc, m), "emb1", emb_top=e1)
            r[m] = next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)
        f = features(it["question"], top, sc, "emb_rank")
        label = None
        if f is not None and (r["a"] == 1) != (r["b"] == 1):
            label = int(r["b"] == 1)
        Q.append(dict(set=name, qid=it["qid"], r=r, f=f, label=label))
    dev = [x for x in Q if x["set"] in DEV]
    hold = [x for x in Q if x["set"] not in DEV]

    def score(items, choose):
        rr = h1 = 0
        for x in items:
            rk = x["r"][choose(x)] if x["f"] is not None else x["r"]["a"]
            rr += 1 / rk if rk else 0
            h1 += rk == 1
        return rr / len(items), h1 / len(items)

    def fit(train):
        tr = [x for x in train if x["label"] is not None]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(np.array([x["f"] for x in tr]), np.array([x["label"] for x in tr]))
        return clf
    diff = [x for x in dev if x["f"] is not None]
    info = [x for x in diff if x["label"] is not None]
    print(f"개발셋 {len(dev)}문항: 1위가 다른 문항 {len(diff)}, 그중 한쪽만 정답(학습에 쓰는 문항) {len(info)} (base 쪽 정답 {sum(x['label'] for x in info)}, nano 쪽 정답 {len(info) - sum(x['label'] for x in info)})")
    c_mrr, c_h1 = score(dev, lambda x: "c")
    a_mrr, a_h1 = score(dev, lambda x: "a")
    b_mrr, b_h1 = score(dev, lambda x: "b")
    up_mrr, up_h1 = score(dev, lambda x: "b" if (x["r"]["b"] or 9) < (x["r"]["a"] or 9) else "a")
    cv_mrr, cv_h1, better, worse = [], [], [], []
    for seed in range(20):
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(dev))
        choice = {}
        for fold in range(5):
            test = [dev[i] for i in perm[fold::5]]
            tid = {(x["set"], x["qid"]) for x in test}
            clf = fit([x for x in dev if (x["set"], x["qid"]) not in tid])
            for x in test:
                if x["f"] is not None:
                    choice[(x["set"], x["qid"])] = "b" if clf.predict(np.array([x["f"]]))[0] == 1 else "a"
        m, h = score(dev, lambda x: choice[(x["set"], x["qid"])])
        cv_mrr.append(m)
        cv_h1.append(h)
        better.append(sum((x["r"][choice[(x["set"], x["qid"])]] or 9) < (x["r"]["c"] or 9) for x in diff))
        worse.append(sum((x["r"][choice[(x["set"], x["qid"])]] or 9) > (x["r"]["c"] or 9) for x in diff))
    print("개발셋 MRR@5 / Hit@1")
    print(f"  항상 nano 쪽(a) {a_mrr:.4f} / {a_h1:.3f} | 항상 base 쪽(b) {b_mrr:.4f} / {b_h1:.3f} | 규칙 c {c_mrr:.4f} / {c_h1:.3f} | 상한 {up_mrr:.4f} / {up_h1:.3f}")
    print(f"  학습 규칙(5-fold × 시드 20개): MRR@5 평균 {statistics.mean(cv_mrr):.4f} (최소 {min(cv_mrr):.4f}, 최대 {max(cv_mrr):.4f}) / Hit@1 평균 {statistics.mean(cv_h1):.4f} (최소 {min(cv_h1):.3f}, 최대 {max(cv_h1):.3f})"
          f" | 규칙 c 대비 개선 문항 평균 {statistics.mean(better):.1f}, 악화 문항 평균 {statistics.mean(worse):.1f}")
    adopt = statistics.mean(cv_h1) - c_h1 >= 0.005
    print(f"  채택 기준(교차 검증 Hit@1이 c보다 0.005 이상 높음): {statistics.mean(cv_h1) - c_h1:+.4f} → {'채택' if adopt else '기각, 규칙 c 유지'}")
    clf = fit(dev)
    coef = clf[-1].coef_[0]
    print("  전체 개발셋으로 학습한 계수(표준화 특징, +면 base 쪽): " + ", ".join(f"{n} {w:+.2f}" for n, w in sorted(zip(FEATS, coef), key=lambda t: -abs(t[1]))))
    (OUT / "u1_result.json").write_text(json.dumps({"adopt": bool(adopt), "cv_h1": statistics.mean(cv_h1), "c_h1": c_h1, "cv_mrr": statistics.mean(cv_mrr), "c_mrr": c_mrr}), encoding="utf-8")
    if adopt or a.force:
        hm, hh = score(hold, lambda x: "b" if clf.predict(np.array([x["f"]]))[0] == 1 else "a")
        cm, ch = score(hold, lambda x: "c")
        print(f"  홀드아웃(한 번만): 학습 규칙 {hm:.4f} / {hh:.3f} | 규칙 c {cm:.4f} / {ch:.3f}")
    if a.src and (adopt or a.force):
        cstore = json.loads((OUT / "scores_contest.json").read_text(encoding="utf-8"))
        out, nb = [], 0
        for r, top, e1 in contest_top(a.src, a.k):
            sc = [cstore[f"{r['id']}|{p['ci']}"] for p in top]
            f = features(r["question"], top, sc, "emb")
            mode = "a"
            if f is not None and clf.predict(np.array([f]))[0] == 1:
                mode = "b"
                nb += 1
            t5 = select5(r["question"], arrange(r["question"], top, sc, mode), "emb1", emb_top={"text": e1["text"], "page": e1["page"]})
            out.append({"id": r["id"], "question": r["question"], "contexts": [p["text"][:500] for p in t5]})
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | base 쪽을 1위로 고른 문항 {nb}/250")


if __name__ == "__main__":
    main()
