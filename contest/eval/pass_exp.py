"""run41~43: 제출 본문 실험(기호 정리 / 채움 방향 / 중복 교체)을 자체 셋에서 오프라인 채점한다. API 호출·재순위 없음.
순위는 --order로 고른다: run31(run20 캐시 N=50 + 특약 혼동 보정 δ=1.0 λ=2.0) 또는 run39(run35 캐시 N=100, 보정 없음). 상위 10개 후보에서 5개를 만든다(대회 후보 파일과 같은 조건).
지표 순서: MRR@5 / Hit@5 / Hit@1.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.clause_prior_exp import adjust  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import _load, build_top5, clean_text  # noqa: E402
from eval.judge import coverage  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

DEV = ["바텀업", "탑다운", "탑다운2", "synth"]
CONFIGS = [  # 이름, 채움, 정리, 중복 기준, 비교 기준
    ("run40 앞쪽", "front", False, None, None),
    ("run41 앞쪽+정리", "front", True, None, "run40 앞쪽"),
    ("run42 앞뒤균등+정리", "both", True, None, "run41 앞쪽+정리"),
    ("run43 앞쪽+정리+중복0.8", "front", True, 0.8, "run41 앞쪽+정리"),
    ("run43 앞쪽+정리+중복0.9", "front", True, 0.9, "run41 앞쪽+정리"),
    ("run43 앞쪽+정리+중복1.0", "front", True, 1.0, "run41 앞쪽+정리"),
]


def is_table(text):
    return sum(1 for ln in text.split("\n") if ln.strip().startswith("|")) >= 2 or "<br>" in text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="run31", choices=["run31", "run39"])
    a = ap.parse_args()
    src = "run20" if a.order == "run31" else "run35"
    data = json.loads((CONTEST / "runs" / src / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    chunks, _ = _load()
    sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}
    orders, table = {}, {}
    for name, items in sets.items():
        for it, rows in zip(items, data[name]):
            r = adjust(it["question"], rows, 1.0, 2.0) if a.order == "run31" else rows
            orders[(name, it["qid"])] = rerank_filtered(it["question"], r, len(r), k=10, detector=detect_fuzzy)
            gi = max(range(len(chunks)), key=lambda i: coverage(it["gold_text"], chunks[i]["text"]))
            table[(name, it["qid"])] = is_table(it["gold_text"]) or is_table(chunks[gi]["text"])
    print(f"순위: {a.order} | 지표 MRR@5/Hit@5/Hit@1 | 표 구간 문항(개발셋): {sum(v for (n, _), v in table.items() if n in DEV)}개, gold에 <br>·| 가 들어 있는 문항(개발셋): "
          f"{sum(('<br>' in it['gold_text'] or '|' in it['gold_text']) for n in DEV for it in sets[n])}개")
    ranks_by = {}
    for label, mode, clean, dedup, base in CONFIGS:
        line, tot, repl, ranks = [label], [0.0, 0], 0, {}
        tb = {"as": [], "cl": []}
        for name, items in sets.items():
            ret = []
            for it in items:
                top, n = build_top5(it["question"], orders[(name, it["qid"])], mode, clean, dedup)
                repl += n if name in DEV else 0
                ret.append(top)
                ranks[(name, it["qid"])] = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
                if name in DEV and table[(name, it["qid"])]:
                    tb["as"].append(1 / ranks[(name, it["qid"])] if ranks[(name, it["qid"])] else 0)
                    it2 = {**it, "gold_text": clean_text(it["gold_text"])}
                    r2 = next((i + 1 for i, p in enumerate(top) if passage_ok(it2, p, ranges)), None)
                    tb["cl"].append(1 / r2 if r2 else 0)
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            line.append(f"{name} {m['MRR@5']:.4f}/{m['Hit@5']:.3f}/{m['Hit@1']:.3f}")
            if name in DEV:
                tot[0] += m["MRR@5"] * len(items)
                tot[1] += len(items)
        c = Counter("6+" if ranks[("synth", it["qid"])] is None else ranks[("synth", it["qid"])] for it in sets["synth"])
        dist = [c[2], c[3], c[4], c[5], c["6+"]]
        ranks_by[label] = ranks
        extra = ""
        if base:
            b = ranks_by[base]
            dev_keys = [k for k in ranks if k[0] in DEV]
            worse = [k for k in dev_keys if b[k] is not None and (ranks[k] is None or ranks[k] > b[k])]
            lost = [k for k in dev_keys if b[k] is not None and ranks[k] is None]
            better = [k for k in dev_keys if ranks[k] is not None and (b[k] is None or ranks[k] < b[k])]
            extra = f" | {base} 대비(개발셋): 정답→오답(5위 안에서 사라짐) {len(lost)}, 순위 하락 {len(worse)}, 순위 상승 {len(better)}" + (f" {[k[1] for k in worse]}" if worse else "")
        print(" | ".join(line) + f" | 개발셋 가중 {tot[0] / tot[1]:.4f} | synth 실패 순위(2/3/4/5/6↓) {dist}"
              + f" | 표 구간 MRR(gold 그대로 {sum(tb['as']) / len(tb['as']):.4f} / gold도 정리했다면 {sum(tb['cl']) / len(tb['cl']):.4f})"
              + (f" | 상위5 교체(개발셋) {repl}" if dedup is not None else "") + extra, flush=True)


if __name__ == "__main__":
    main()
