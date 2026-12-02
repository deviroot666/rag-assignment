"""run37 synth 1등 실패 전수 분류(호출 없음). 수정 없이 보고용.
 (a) 후보 100개 안에 정답 없음  (a2) 후보 100에는 있으나 Sonnet 입력 20개 밖(KURE가 밀어냄)
 (b) 입력 20개 안에 있는데 Sonnet이 1등으로 못 올림  (c) 특약 혼동: 1등 본문이 정답 본문과 같은데(포함률 0.7↑) 특약 범위가 다름
 (d) 라벨 오류 의심은 사람이 읽고 판단해야 하므로 여기서는 표시하지 않는다.
출력: runs/run37/synth_fail.json
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy, rerank_filtered
from eval.evaluate import load_clause_ranges, passage_ok
from eval.judge import coverage, is_correct
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))["synth"]
cache = json.loads((CONTEST / "runs/run37/llm_rank.json").read_text(encoding="utf-8"))
meta = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
items = json.loads((HERE / "eval_set_synth.json").read_text(encoding="utf-8"))
ranges = load_clause_ranges()
out = []
for it, rows in zip(items, data):
    q = it["question"]
    ci = {(p["text"], p["page"]): p["ci"] for p in rows}
    allo = rerank_filtered(q, rows, len(rows), k=len(rows), detector=detect_fuzzy)
    top = allo[:20]
    r = cache[f"claude-sonnet-5-5|k20|v0|{q}"]
    rk = [x - 1 for x in dict.fromkeys(r["ranking"]) if 1 <= x <= 20][:5]
    order = rk + [j for j in range(20) if j not in rk]
    ok20 = [passage_ok(it, p, ranges) for p in top]
    if ok20[order[0]]:
        continue
    kure_rank = next((i + 1 for i, p in enumerate(allo) if passage_ok(it, p, ranges)), None)
    p1 = top[order[0]]
    m1 = meta[ci[(p1["text"], p1["page"])]]
    srank = next((i + 1 for i, j in enumerate(order[:5]) if ok20[j]), None)
    if kure_rank is None:
        cat = "a"
    elif kure_rank > 20:
        cat = "a2"
    elif is_correct(it["gold_text"], p1["text"]):
        cat = "c"
    else:
        cat = "b"
    gi = next((j for j in range(20) if ok20[j]), None)
    out.append({"qid": it["qid"], "cat": cat, "type": it.get("type"), "kind": it.get("kind"), "special": it.get("special_clause"), "section": it.get("section"),
                "q": q, "gold": it["gold_text"], "gold_page": it["page"], "kure_rank_gold": kure_rank, "sonnet_rank_gold": srank,
                "top1_page": p1["page"], "top1_path": " > ".join(x for x in (m1["section"], m1["gwan"], m1["jo"]) if x), "top1_cov": round(coverage(it["gold_text"], p1["text"]), 2),
                "top1": p1["text"], "quote": r["quote"], "gold_chunk": top[gi]["text"] if gi is not None else None,
                "detected_special": bool(detect_fuzzy(q))})
(CONTEST / "runs/run37/synth_fail.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
from collections import Counter
print(len(out), Counter(x["cat"] for x in out))
for x in out:
    print(f"\n[{x['qid']} {x['cat']} {x['type']} kind={x['kind']} 특약={x['special']} KURE순위={x['kure_rank_gold']} Sonnet순위={x['sonnet_rank_gold']} gold_p={x['gold_page']} top1_p={x['top1_page']} cov={x['top1_cov']}]")
    print(" Q:", x["q"][:130])
    print(" G:", x["gold"][:170].replace("\n", " "))
    print(" T1:", x["top1_path"], "|", x["top1"][:200].replace("\n", " "))
    print(" 인용:", x["quote"][:120].replace("\n", " "))
