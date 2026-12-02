"""측정 보정: synth 정답(gold_text)에서 <br>과 세로줄을 지운 판(eval_set_synth_clean.json)을 만들고 기존 구성의 synth 점수를 다시 계산한다.
구성(순위·본문)은 그대로이고 채점 기준만 바뀌므로 '개선'이 아니라 '측정 보정'이다. 다른 평가셋 정답에는 기호가 없어 점수가 바뀌지 않는다. 호출 없음.
"""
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
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import build_top5, clean_text  # noqa: E402

items = json.loads((HERE / "eval_set_synth.json").read_text(encoding="utf-8"))
clean_items = [{**it, "gold_text": clean_text(it["gold_text"]).strip()} if ("<br>" in it["gold_text"] or "|" in it["gold_text"]) else it for it in items]
changed = sum(a["gold_text"] != b["gold_text"] for a, b in zip(items, clean_items))
(HERE / "eval_set_synth_clean.json").write_text(json.dumps(clean_items, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"eval_set_synth_clean.json 저장: 242문항 중 정답이 바뀐 문항 {changed}개")
ranges = load_clause_ranges()
c20 = json.loads((CONTEST / "runs/run20/rerank_cache.json").read_text(encoding="utf-8"))["synth"]
c35 = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))["synth"]
llm = json.loads((CONTEST / "runs/run37/llm_rank.json").read_text(encoding="utf-8"))


def o31(it, rows):
    return rerank_filtered(it["question"], adjust(it["question"], rows, 1.0, 2.0), len(rows), k=10, detector=detect_fuzzy)


def o35(it, rows):
    return rerank_filtered(it["question"], rows, len(rows), k=10, detector=detect_fuzzy)


def o37(it, rows):
    top = rerank_filtered(it["question"], rows, len(rows), k=20, detector=detect_fuzzy)
    rk = [x - 1 for x in dict.fromkeys(llm[f"claude-sonnet-5-5|k20|v0|{it['question']}"]["ranking"]) if 1 <= x <= 20][:5]
    return ([top[j] for j in rk] + [p for j, p in enumerate(top) if j not in rk])[:10]


CONF = [("run31 (N=50+보정, 원문)", c20, o31, "none", False), ("run40 (run31 순위+앞쪽)", c20, o31, "front", False),
        ("run41 (run31 순위+앞쪽+정리)", c20, o31, "front", True), ("run42 (run31 순위+앞뒤균등+정리)", c20, o31, "both", True),
        ("run35 KURE N=100 원문", c35, o35, "none", False), ("run39 구성 (N=100+앞쪽)", c35, o35, "front", False),
        ("N=100+앞뒤균등+정리", c35, o35, "both", True), ("run37 Sonnet 원문", c35, o37, "none", False), ("run37 Sonnet+앞뒤균등+정리", c35, o37, "both", True)]
print("synth MRR@5/Hit@5/Hit@1  | 기존 정답 → 기호 제거 정답(측정 보정) | 실패 순위(2/3/4/5/6↓, 보정 후)")
for label, cache, order, mode, clean in CONF:
    out = []
    for gold in (items, clean_items):
        rr, h1, h5, ranks = 0.0, 0, 0, []
        for it, rows in zip(gold, cache):
            top, _ = build_top5(it["question"], order(it, rows), mode, clean)
            r = next((i + 1 for i, p in enumerate(top) if passage_ok(it, p, ranges)), None)
            rr += 1 / r if r else 0
            h1 += r == 1
            h5 += r is not None
            ranks.append(r)
        n = len(gold)
        out.append((rr / n, h5 / n, h1 / n, ranks))
    c = Counter("6+" if r is None else r for r in out[1][3])
    print(f"{label:32} {out[0][0]:.4f}/{out[0][1]:.3f}/{out[0][2]:.3f} → {out[1][0]:.4f}/{out[1][1]:.3f}/{out[1][2]:.3f} ({out[1][0] - out[0][0]:+.4f}) | {[c[2], c[3], c[4], c[5], c['6+']]}")
