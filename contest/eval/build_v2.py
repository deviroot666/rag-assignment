"""v2 빌더: run56 파이프라인은 그대로 두고, 새 기능을 켜고 끌 수 있는 옵션으로 얹는다. 제출 파일은 이 스크립트가 자동 생성하며 같은 명령이면 같은 결과가 나온다(seed 42, 저장된 점수 사용).
유료 API 없음. 대회 질문은 추론 입력으로만 쓰고, 규칙 평가는 synth(기호 제거 정답)로만 한다.

기본(옵션 없음, --scores run54) = run56: bge-m3 후보 300개의 KURE-nano 점수 → 특약 이름 제한 → 상위 20개 → 중복 교체 70% → 5위에 임베딩 1위 → 확장 기호 정리 → 앞뒤 균등 500자.

옵션
 --scores run68   nano 점수를 전체 청크 재순위(run68)에서 가져온다 (synth는 runs/synth_full).
 --zone a|b       [기능 1 구역 합산] 1위를 청크 하나의 점수가 아니라 '제출 본문이 덮는 구역(그 청크 + 채움에 들어오는 앞뒤 이웃 청크)'의 점수로 정한다.
                  a: 구역 내 최고점 + 0.5 × 구역 내 둘째 점수(이웃 최고점), b: 구역 내 상위 2개 합. 후보는 nano 상위 20개, 동점이면 자기 점수 순. 2위 이하는 원래 순서.
 --vote           [기능 2 3자 투표] nano·KURE-base·Qwen3 각각의 1위 중 2개 이상이 같은 구역(같은 청크 또는 이웃 청크)이면 그것을 1위로, 모두 다르면 배치 c.
                  Qwen3는 nano 상위 10개와 base 상위 10개의 합집합에만 적용한다.
 --arr c|ref      (비교용) c: run73의 배치 c, ref: run82의 Qwen3 심판 배치.
 --slots base|bm25 [기능 3 5칸 다양화] 1위 그대로, 2~3위는 nano 차순위 중 1위와 구역이 겹치지 않는 것(이웃 청크 제외), 4위는 KURE-base의 1위(또는 BM25 1위), 5위는 임베딩 1위.
                  이미 위 칸에 있으면 그 순위표의 다음 후보로 넘긴다.
본문 구성(확장 정리 + 앞뒤 균등 + 중복 교체 70%)은 모든 옵션에서 run56과 같다.

사용
  python -m eval.build_v2 --table                       # synth 비교표(가진 점수로 가능한 구성 전부)
  python -m eval.build_v2 --scores run54 --vote --run run85      # synth 채점 + 대회 파일 runs/run85/submission_run85.json
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import _load, clean_ext, fill  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.select5 import select5  # noqa: E402

K = 20
V2 = CONTEST / "runs" / "v2"
MODELS = {"base": ("nlpai-lab/KURE-Reranker-base", 4), "qwen": ("Qwen/Qwen3-Reranker-0.6B", 8)}
CHUNKS, POS = _load()
META = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))


# ── 데이터 ────────────────────────────────────────────
def _jsonl(f):
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                d = json.loads(line)
                out[d["id"]] = d["scores"]
            except Exception:
                pass
    return out


def load_questions(split, scores):
    """[(키, 질문, 문항 또는 None, rows)] rows = [{text, page, ci, score, emb}] (emb = 임베딩 순위, 없으면 999)"""
    out = []
    if split == "synth":
        items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
        cache = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))["synth"]
        full = _jsonl(CONTEST / "runs/synth_full/full_scores.jsonl") if scores == "run68" else None
        for it, rows in zip(items, cache):
            emb = {p["ci"]: p["emb_rank"] for p in rows}
            if full is None:
                r = [{"text": p["text"], "page": p["page"], "ci": p["ci"], "score": p["score"], "emb": p["emb_rank"]} for p in rows]
            else:
                if it["qid"] not in full:
                    continue
                r = [{"text": c["text"][:500], "page": c["page"], "ci": i, "score": s, "emb": emb.get(i, 999)} for i, (c, s) in enumerate(zip(CHUNKS, full[it["qid"]]))]
            out.append((it["qid"], it["question"], it, r))
    else:
        s54 = json.loads((CONTEST / "runs/run54/scores_contest.json").read_text(encoding="utf-8"))
        full = _jsonl(CONTEST / "runs/run68/full_scores.jsonl") if scores == "run68" else None
        for rec in s54:
            emb = {c["ci"]: min(c["ranks"]) for c in rec["cands"]}
            if full is None:
                r = [{"text": CHUNKS[c["ci"]]["text"][:500], "page": c["page"], "ci": c["ci"], "score": c["score"], "emb": min(c["ranks"])} for c in rec["cands"]]
            else:
                r = [{"text": c["text"][:500], "page": c["page"], "ci": i, "score": s, "emb": emb.get(i, 999)} for i, (c, s) in enumerate(zip(CHUNKS, full[rec["id"]]))]
            out.append((rec["id"], rec["question"], None, r))
    return out


class Aux:
    """KURE-base·Qwen3 점수 저장소. 기존 저장분(run58, run82q)을 읽고, 없는 쌍은 GPU로 계산해 runs/v2/에 저장한다."""

    def __init__(self, split):
        self.split = split
        V2.mkdir(parents=True, exist_ok=True)
        self.store = {}
        for m, src in (("base", "run58"), ("qwen", "run82q")):
            f = V2 / f"{m}_{split}.json"
            s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            g = CONTEST / "runs" / src / ("base_scores_self.json" if split == "synth" else "scores_contest.json")
            if g.exists():
                old = json.loads(g.read_text(encoding="utf-8"))
                if split == "synth":
                    items = json.loads((HERE / "eval_set_synth_clean.json").read_text(encoding="utf-8"))
                    for k, v in old.items():
                        name, qi, ci = k.split("|")
                        if name == "synth":
                            s[f"{items[int(qi)]['qid']}|{ci}"] = v
                else:
                    s.update(old)
            self.store[m] = s

    def ensure(self, m, jobs):
        """jobs: [(키, 질문, ci)]. 없는 것만 계산."""
        s = self.store[m]
        todo = [(k, q, ci) for k, q, ci in dict.fromkeys(jobs) if f"{k}|{ci}" not in s]
        if not todo:
            return
        import torch
        from sentence_transformers import CrossEncoder
        torch.manual_seed(42)
        name, bs = MODELS[m]
        print(f"[{m}] 새로 계산할 쌍 {len(todo)}개 ({self.split})", flush=True)
        ce = CrossEncoder(name, device="cuda", max_length=600, model_kwargs={"torch_dtype": torch.float16})
        t0 = time.time()
        f = V2 / f"{m}_{self.split}.json"
        for b in range(0, len(todo), 400):
            part = todo[b:b + 400]
            sc = ce.predict([(q, _prefix(META[ci], "path") + clean_ext(CHUNKS[ci]["text"][:500]).strip()) for _, q, ci in part], batch_size=bs, show_progress_bar=False)
            for (k, _, ci), x in zip(part, sc):
                s[f"{k}|{ci}"] = float(x)
            f.write_text(json.dumps(s), encoding="utf-8")
            print(f"  {min(b + 400, len(todo))}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
        del ce
        torch.cuda.empty_cache()

    def get(self, m, key, ci):
        return self.store[m][f"{key}|{ci}"]


# ── 순위 ──────────────────────────────────────────────
def by_score(q, cands, scores, k=None):
    """점수순 + 특약 이름 제한(감지된 특약 범위 먼저). 입력 순서가 동점 처리 순서다."""
    rows = [{"text": p["text"], "page": p["page"], "score": s} for p, s in zip(cands, scores)]
    idx = {(p["text"], p["page"]): p for p in cands}
    return [idx[(p["text"], p["page"])] for p in rerank_filtered(q, rows, len(rows), k=k or len(rows), detector=detect_fuzzy)]


def zgap(scores):
    s = sorted(scores, reverse=True)
    return (s[0] - s[1]) / (statistics.pstdev(scores) or 1.0)


def zone_first(q, top, score_of, mode):
    """기능 1: 구역 점수로 1위를 다시 정한다. 구역 = 그 청크와 채움에 들어오는 앞뒤 이웃 청크(ci±1)."""
    w = 0.5 if mode == "a" else 1.0

    def zscore(p):
        mem = sorted((score_of[c] for c in (p["ci"] - 1, p["ci"], p["ci"] + 1) if c in score_of), reverse=True)
        return mem[0] + w * (mem[1] if len(mem) > 1 else 0.0)
    first = by_score(q, top, [zscore(p) for p in top])[0]
    return [first] + [p for p in top if p is not first]


def arrange_c(q, top, bsc):
    """배치 c(run73): 모델 안에서 표준화한 1·2위 점수 차이가 큰 모델의 1위를 1위로, 다른 모델의 1위를 2위로, 이후 앞선 모델의 순서."""
    b_order = by_score(q, top, bsc)
    lead, other = (top, b_order) if zgap([p["score"] for p in top]) >= zgap(bsc) else (b_order, top)
    out = [lead[0]] + ([other[0]] if other[0] is not lead[0] else [])
    return out + [p for p in lead if all(p is not x for x in out)]


def arrange_ref(q, top, bsc, qsc_of):
    """Qwen3 심판(run82): nano·base 1위가 다르면 Qwen3 점수가 높은 쪽을 1위로."""
    b_order = by_score(q, top, bsc)
    if b_order[0] is top[0]:
        return list(top)
    lead, other = (b_order, top) if qsc_of(b_order[0]["ci"]) > qsc_of(top[0]["ci"]) else (top, b_order)
    out = [lead[0], other[0]]
    return out + [p for p in lead if all(p is not x for x in out)]


def union10(q, top, bsc):
    b_order = by_score(q, top, bsc)
    u = list(top[:10])
    return u + [p for p in b_order[:10] if all(p is not x for x in u)], b_order


def arrange_vote(q, top, bsc, qsc_of):
    """기능 2: 3자 투표. 같은 구역 = 같은 청크이거나 이웃 청크(|ci 차이| ≤ 1)."""
    u, b_order = union10(q, top, bsc)
    q_order = by_score(q, u, [qsc_of(p["ci"]) for p in u])
    t = {"n": top[0], "b": b_order[0], "q": q_order[0]}
    same = lambda x, y: abs(t[x]["ci"] - t[y]["ci"]) <= 1  # noqa: E731
    grp = next(([x, y] for x, y in (("n", "b"), ("n", "q"), ("b", "q")) if same(x, y)), None)
    if grp is None:
        return arrange_c(q, top, bsc), "c"
    for m in "nbq":
        if m not in grp and any(same(m, g) for g in grp):
            grp.append(m)
    votes = {}
    for m in grp:
        votes[t[m]["ci"]] = votes.get(t[m]["ci"], 0) + 1
    win = max(grp, key=lambda m: (votes[t[m]["ci"]], -"nbq".index(m)))  # 같은 청크 표가 많은 쪽, 동수면 nano > base > qwen
    out = [t[win]] + [t[m] for m in "nbq" if m not in grp and t[m] is not t[win]]
    return out + [p for p in top if all(p is not x for x in out)], "vote"


def bm25_orders(questions):
    """글자 2-gram BM25(위계 접두어 포함 색인) 순위. 형태소 분석기가 없어 형태소 BM25는 아님."""
    from eval.hybrid_weighted_exp import bm25_matrix
    path_txt = [_prefix(m, "path") + c["text"] for c, m in zip(CHUNKS, META)]
    return bm25_matrix(path_txt, questions)


def slots5(top, fourth, emb_sorted):
    """기능 3: 5칸 다양화. top[0]은 그대로. 돌려주는 값: passage 5개."""
    kept, kept_ci = [], []

    def add(p):
        if p["ci"] in kept_ci:
            return False
        own = clean_ext(p["text"]).strip()
        if any(coverage(own, k["text"]) >= 0.7 - 1e-12 for k in kept):
            return False
        kept.append(fill("", p, "both", None, "ext"))
        kept_ci.append(p["ci"])
        return True
    add(top[0])
    for p in top[1:]:
        if len(kept) == 3:
            break
        if abs(p["ci"] - top[0]["ci"]) > 1:
            add(p)
    for src in (fourth, emb_sorted):
        for p in src:
            if add(p):
                break
    for p in top:  # 칸이 남으면 nano 순서로 채운다
        if len(kept) == 5:
            break
        add(p)
    for p in top:
        if len(kept) == 5:
            break
        if p["ci"] not in kept_ci:
            kept.append(fill("", p, "both", None, "ext"))
            kept_ci.append(p["ci"])
    return kept


def run_config(split, cfg, aux=None, verbose=False):
    """cfg = {scores, zone, arr(None|c|ref|vote), slots(None|base|bm25)} → [(키, 질문, 문항, passage 5개)]"""
    qs = load_questions(split, cfg["scores"])
    need_base = cfg.get("arr") in ("c", "ref", "vote") or cfg.get("slots") == "base"
    need_qwen = cfg.get("arr") in ("ref", "vote")
    aux = aux or (Aux(split) if (need_base or need_qwen) else None)
    prep = []
    for key, q, it, rows in qs:
        top = by_score(q, rows, [p["score"] for p in rows], k=K)
        if cfg.get("zone"):
            top = zone_first(q, top, {p["ci"]: p["score"] for p in rows}, cfg["zone"])
        prep.append((key, q, it, rows, top))
    if need_base:
        aux.ensure("base", [(key, q, p["ci"]) for key, q, _, _, top in prep for p in top])
    if need_qwen:
        jobs = []
        for key, q, _, _, top in prep:
            u, _ = union10(q, top, [aux.get("base", key, p["ci"]) for p in top])
            jobs += [(key, q, p["ci"]) for p in u]
        aux.ensure("qwen", jobs)
    bm = bm25_orders([q for _, q, _, _, _ in prep]) if cfg.get("slots") == "bm25" else None
    out, stat = [], {}
    for n, (key, q, it, rows, top) in enumerate(prep):
        order = list(top)
        if need_base:
            bsc = [aux.get("base", key, p["ci"]) for p in top]
        if cfg.get("arr") == "c":
            order = arrange_c(q, top, bsc)
        elif cfg.get("arr") == "ref":
            order = arrange_ref(q, top, bsc, lambda ci: aux.get("qwen", key, ci))
        elif cfg.get("arr") == "vote":
            order, how = arrange_vote(q, top, bsc, lambda ci: aux.get("qwen", key, ci))
            stat[how] = stat.get(how, 0) + 1
        emb_sorted = sorted(rows, key=lambda p: p["emb"])
        if cfg.get("slots"):
            if cfg["slots"] == "base":
                fourth = by_score(q, top, bsc)
            else:
                brow = [{"text": c["text"][:500], "page": c["page"], "ci": i} for i, c in enumerate(CHUNKS)]
                fourth = by_score(q, brow, [float(x) for x in bm[n]], k=10)
            t5 = slots5(order, fourth, emb_sorted)
        else:
            e1 = emb_sorted[0]
            t5 = select5(q, order, "emb1", emb_top={"text": e1["text"], "page": e1["page"]})
        out.append((key, q, it, t5))
    if verbose and stat:
        print(f"  투표 결과: 2개 이상 같은 구역 {stat.get('vote', 0)}문항, 모두 달라 배치 c {stat.get('c', 0)}문항")
    return out


def synth_metrics(res, ranges):
    ranks = {key: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None) for key, _, it, t5 in res}
    n = len(ranks)
    return {"n": n, "hit1": sum(r == 1 for r in ranks.values()) / n, "hit5": sum(r is not None for r in ranks.values()) / n,
            "mrr": sum(1 / r if r else 0 for r in ranks.values()) / n, "ranks": ranks}


def label(cfg):
    parts = [f"점수 {cfg['scores']}"]
    if cfg.get("zone"):
        parts.append("구역 합산 " + {"a": "(가) 최고점+0.5×둘째", "b": "(나) 상위 2개 합"}[cfg["zone"]])
    if cfg.get("arr"):
        parts.append({"c": "배치 c", "ref": "Qwen3 심판", "vote": "3자 투표"}[cfg["arr"]])
    if cfg.get("slots"):
        parts.append("5칸 다양화(4위 " + {"base": "KURE-base 1위", "bm25": "BM25 글자 2-gram 1위"}[cfg["slots"]] + ")")
    return " + ".join(parts)


TABLE = [
    ("run56 방식(기준)", {"scores": "run54"}),
    ("run73 방식(배치 c)", {"scores": "run54", "arr": "c"}),
    ("기능 2: 3자 투표", {"scores": "run54", "arr": "vote"}),
    ("비교: Qwen3 심판(run82 방식)", {"scores": "run54", "arr": "ref"}),
    ("기능 3: 5칸 다양화(4위 base)", {"scores": "run54", "slots": "base"}),
    ("기능 3 변형: 4위 BM25(글자 2-gram)", {"scores": "run54", "slots": "bm25"}),
    ("run68 방식(전체 청크 점수)", {"scores": "run68"}),
    ("기능 1 (가): 구역 최고점+0.5×둘째", {"scores": "run68", "zone": "a"}),
    ("기능 1 (나): 구역 상위 2개 합", {"scores": "run68", "zone": "b"}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--only", nargs="*", help="--table에서 이름에 이 글자가 든 줄만")
    ap.add_argument("--scores", default="run54", choices=["run54", "run68"])
    ap.add_argument("--zone", choices=["a", "b"])
    ap.add_argument("--vote", action="store_true")
    ap.add_argument("--arr", choices=["c", "ref"])
    ap.add_argument("--slots", choices=["base", "bm25"])
    ap.add_argument("--run")
    a = ap.parse_args()
    ranges = load_clause_ranges()
    if a.table:
        aux = Aux("synth")
        base, c73 = None, None
        print("synth(기호 제거 정답) | Hit@1 / Hit@5 / MRR@5 | run56 대비 | run73 대비 | run56 방식 대비 1위가 좋아진·나빠진 문항")
        for name, cfg in TABLE:
            if a.only and not any(o in name for o in a.only) and "기준" not in name and "run73" not in name:
                continue
            if cfg["scores"] == "run68" and len(_jsonl(CONTEST / "runs/synth_full/full_scores.jsonl")) < 242:
                print(f"{name}: synth 전체 청크 점수가 아직 다 계산되지 않아 건너뜀")
                continue
            m = synth_metrics(run_config("synth", cfg, aux, verbose=True), ranges)
            base = base or m
            if cfg.get("arr") == "c" and cfg["scores"] == "run54" and not cfg.get("slots"):
                c73 = m
            d56 = f"{m['hit1'] - base['hit1']:+.3f} / {m['hit5'] - base['hit5']:+.3f} / {m['mrr'] - base['mrr']:+.4f}"
            d73 = f"{m['hit1'] - c73['hit1']:+.3f} / {m['hit5'] - c73['hit5']:+.3f} / {m['mrr'] - c73['mrr']:+.4f}" if c73 else "-"
            up = sum(m["ranks"][k] == 1 and base["ranks"].get(k) != 1 for k in m["ranks"])
            dn = sum(base["ranks"].get(k) == 1 and m["ranks"][k] != 1 for k in m["ranks"])
            print(f"{name} (n={m['n']}): {m['hit1']:.3f} / {m['hit5']:.3f} / {m['mrr']:.4f} | {d56} | {d73} | +{up} / -{dn}", flush=True)
        return
    cfg = {"scores": a.scores, "zone": a.zone, "arr": "vote" if a.vote else a.arr, "slots": a.slots}
    print("구성:", label(cfg))
    m = synth_metrics(run_config("synth", cfg, verbose=True), ranges)
    print(f"synth: Hit@1 {m['hit1']:.3f} / Hit@5 {m['hit5']:.3f} / MRR@5 {m['mrr']:.4f} (n={m['n']})")
    if a.run:
        res = run_config("contest", cfg, verbose=True)
        out = [{"id": key, "question": q, "contexts": [p["text"][:500] for p in t5]} for key, q, _, t5 in res]
        d = CONTEST / "runs" / a.run
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"submission_{a.run}.json"
        path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
        errs, size = check_format(path)
        r56 = json.loads((CONTEST / "runs/run56/submission.json").read_text(encoding="utf-8"))["results"]
        d1 = sum(x["contexts"][0] != y["contexts"][0] for x, y in zip(out, r56))
        d5 = sum(set(x["contexts"]) != set(y["contexts"]) for x, y in zip(out, r56))
        same = all(x["contexts"] == y["contexts"] for x, y in zip(out, r56))
        print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) → {path}")
        print(f"run56 대비: 1위가 달라진 문항 {d1}/250, 5위 안 구성이 달라진 문항 {d5}/250" + (" (run56과 완전히 같음)" if same else ""))
        (d / "config.json").write_text(json.dumps({"run": a.run, "구성": label(cfg), "옵션": cfg, "명령": "python -m eval.build_v2 " + " ".join(sys.argv[1:]),
                                                   "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not errs:
            send = CONTEST / "runs" / "_send"
            send.mkdir(exist_ok=True)
            (send / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
