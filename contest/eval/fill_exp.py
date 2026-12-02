"""run39 B: 이웃 채움 방식 비교(오프라인, API 호출 없음). 순위는 run35(bge-m3 N=100 → KURE+접두어 → 특약 제한) KURE 단독 그대로, 상위 5개 본문만 바꾼다.
보고: 세트별 MRR@5/Hit@1/Hit@5, synth 실패의 정답 순위 분포, 정답이 오답으로 바뀐 건수(상위 5개 passage 단위 / 질문 1등 단위).
사용: python -m eval.fill_exp [--src run35]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import evaluate, load_clause_ranges, normalize_retrieved, passage_ok  # noqa: E402
from eval.fill import bge_embed, fill  # noqa: E402
from eval.rerank_embed_sweep import SETS  # noqa: E402

MODES = ["none", "back", "front", "both", "qwin"]
DEV = ["바텀업", "탑다운", "탑다운2", "synth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="run35")
    a = ap.parse_args()
    data = json.loads((CONTEST / "runs" / a.src / "rerank_cache.json").read_text(encoding="utf-8"))
    ranges = load_clause_ranges()
    embed = bge_embed()
    res = {}
    for mode in MODES:
        t0 = time.time()
        row = {"flip_p": 0, "gain_p": 0, "flip_q": 0, "gain_q": 0}
        for name, f in SETS.items():
            items = json.loads((HERE / f).read_text(encoding="utf-8"))
            ret, ranks = [], []
            for it, rows in zip(items, data[name]):
                top = rerank_filtered(it["question"], rows, len(rows), k=len(rows), detector=detect_fuzzy)
                new5 = [fill(it["question"], p, mode, embed) for p in top[:5]]
                ok0 = [passage_ok(it, p, ranges) for p in top]
                ok1 = [passage_ok(it, p, ranges) for p in new5]
                if name in DEV:
                    row["flip_p"] += sum(a_ and not b_ for a_, b_ in zip(ok0[:5], ok1))
                    row["gain_p"] += sum(b_ and not a_ for a_, b_ in zip(ok0[:5], ok1))
                    row["flip_q"] += ok0[0] and not ok1[0]
                    row["gain_q"] += ok1[0] and not ok0[0]
                r = next((i + 1 for i, x in enumerate(ok1) if x), None)
                if r is None:  # 5위 밖은 원래 순위(채우지 않은 본문) 기준
                    r = next((i + 1 for i, x in enumerate(ok0) if x and i >= 5), None)
                ranks.append(r)
                ret.append(new5)
            m, _ = evaluate(items, normalize_retrieved(ret, {}), ranges)
            row[name] = (m["MRR@5"], m["Hit@1"], m["Hit@5"])
            if name == "synth":
                c = Counter("6+" if (r is None or r > 5) else r for r in ranks if r != 1)
                row["synth_dist"] = [c[2], c[3], c[4], c[5], c["6+"]]
        n = {k: len(json.loads((HERE / SETS[k]).read_text(encoding="utf-8"))) for k in DEV}
        row["dev_avg"] = sum(row[k][0] * n[k] for k in DEV) / sum(n.values())
        row["sec"] = time.time() - t0
        res[mode] = row
        print(f"[{mode}] " + " | ".join(f"{k} {row[k][0]:.4f}/{row[k][1]:.3f}/{row[k][2]:.3f}" for k in SETS)
              + f" | 개발셋 가중 {row['dev_avg']:.4f} | synth 실패 순위(2/3/4/5/6↓) {row['synth_dist']}"
              + f" | 개발셋 정답→오답 passage {row['flip_p']} (1등 {row['flip_q']}) / 오답→정답 passage {row['gain_p']} (1등 {row['gain_q']}) | {row['sec']:.0f}초", flush=True)
    out = CONTEST / "runs" / "run39"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fill_exp.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
