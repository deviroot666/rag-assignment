"""검색 진단표: 질의마다 정답 조각이 e5 Top-30과 재순위에서 어디에 있는지 CSV로 낸다. retriever.py는 수정하지 않는다.

사용: python eval/diag_table.py eval/diag_table_example.json [--out eval/results/diag_table.csv] [--check-emb]

입력 JSON(목록): [{"query": "질의", "gold_ids": ["c00123", ...], "k": 5, "section": "선택: 특약 필터"}, ...]
  k는 최종 Top-k(기본 5), section을 주면 retriever.search와 똑같이 그 구간 청크만 후보로 쓴다.

CSV 열(질의 x 정답 조각마다 1행):
  e5_rank_all     : 후보 전체(section 필터 적용 후)에서 e5 유사도 순위 (1이 최고)
  in_top30        : e5 Top-30 후보에 들었는지
  rerank_rank     : 후보 30개 중 재순위 후 순위 (후보에 없으면 빈 칸)
  in_topk         : 재순위 후 최종 Top-k에 들었는지
  top1_id/top1_score : 그 질의에서 재순위 1위 조각과 점수 (정답과 비교용)
  tokens_pair     : 재순위 모델이 보는 (질의, 정답 원문) 쌍의 토큰 길이, truncated_rerank : max_length 초과로 잘리는지
  tokens_e5       : e5가 보는 원문(passage:) 토큰 길이, truncated_e5 : e5 max_seq_length 초과로 잘리는지
  text_head200    : 정답 원문 앞 200자
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import retriever  # noqa: E402


def load_cases(path):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(cases, dict):  # {"cases": [...]} 형태도 허용
        cases = cases.get("cases", [])
    for c in cases:
        if "query" not in c or not c.get("gold_ids"):
            sys.exit(f"query와 gold_ids가 필요합니다: {c}")
    return cases


def diagnose(case, st):
    """retriever.search와 같은 절차를 그대로 따라가며 순위를 기록한다(검색기 코드는 호출만 하고 고치지 않는다)."""
    rows, ce, emb_model = st["rows"], st["ce"], st["emb_model"]
    query, k, section = case["query"], int(case.get("k", 5)), case.get("section") or None
    q = emb_model.encode(["query: " + query], normalize_embeddings=True)[0]
    sims = st["emb"] @ q
    order = list(sims.argsort()[::-1])
    if section:
        order = [i for i in order if section in rows[i]["section"]]
    e5_rank = {rows[i]["id"]: r + 1 for r, i in enumerate(order)}
    cand_idx = order[:retriever.N_CANDIDATES]
    cands = [rows[i] for i in cand_idx]
    scores = ce.predict([(query, c["text"]) for c in cands], batch_size=16, show_progress_bar=False)
    ranked = sorted(zip(cands, scores), key=lambda x: -float(x[1]))
    rerank = {c["id"]: (r + 1, float(sc)) for r, (c, sc) in enumerate(ranked)}
    by_id = {r["id"]: r for r in rows}
    sim_of = {rows[i]["id"]: float(sims[i]) for i in order}
    e5_max = getattr(emb_model, "max_seq_length", None)
    ce_max = getattr(ce, "max_seq_length", None) or getattr(ce, "max_length", None)
    out = []
    for gid in case["gold_ids"]:
        row = by_id.get(gid)
        if row is None:
            out.append({"query": query, "gold_id": gid, "error": "chunks.json에 없는 ID"})
            continue
        rr = rerank.get(gid)
        pair = len(ce.tokenizer(query, row["text"], truncation=False)["input_ids"])
        e5len = len(emb_model.tokenizer("passage: " + row["text"], truncation=False)["input_ids"])
        out.append({
            "query": query, "gold_id": gid, "page": row["page"], "section": row["section"], "clause": row["clause"],
            "section_filter": section or "", "k": k,
            "e5_rank_all": e5_rank.get(gid, ""), "e5_sim": round(sim_of[gid], 4) if gid in sim_of else "",
            "in_top30": int(gid in rerank), "rerank_rank": rr[0] if rr else "", "rerank_score": round(rr[1], 3) if rr else "",
            "in_topk": int(bool(rr) and rr[0] <= k),
            "top1_id": ranked[0][0]["id"], "top1_page": ranked[0][0]["page"], "top1_score": round(float(ranked[0][1]), 3),
            "tokens_pair": pair, "rerank_max_length": ce_max, "truncated_rerank": int(ce_max is not None and pair > ce_max),
            "tokens_e5": e5len, "e5_max_seq_length": e5_max, "truncated_e5": int(e5_max is not None and e5len > e5_max),
            "text_head200": row["text"][:200].replace("\n", " ").replace("\r", " "), "error": ""})
    return out


def check_emb(st, n=5):
    """저장된 임베딩(chunk_emb.npy)이 'passage: ' 접두어로 만든 것인지, 접두어 없이 만든 것인지 코사인으로 확인한다."""
    import numpy as np
    rows, emb_model = st["rows"], st["emb_model"]
    idx = np.linspace(0, len(rows) - 1, n).astype(int)
    with_p = emb_model.encode(["passage: " + rows[i]["text"] for i in idx], normalize_embeddings=True)
    no_p = emb_model.encode([rows[i]["text"] for i in idx], normalize_embeddings=True)
    print("저장 임베딩과의 코사인 (표본 %d개): 'passage: ' 접두어 %.4f / 접두어 없음 %.4f" % (
        n, float(np.mean([st["emb"][i] @ with_p[j] for j, i in enumerate(idx)])),
        float(np.mean([st["emb"][i] @ no_p[j] for j, i in enumerate(idx)]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", help="질의와 정답 조각 ID가 든 JSON")
    ap.add_argument("--out", default=str(HERE / "results" / "diag_table.csv"))
    ap.add_argument("--check-emb", action="store_true", help="저장 임베딩의 접두어 여부도 확인")
    a = ap.parse_args()
    cases = load_cases(a.cases)
    st = retriever._state()
    result = []
    for c in cases:
        result.extend(diagnose(c, st))
    fields = ["query", "gold_id", "page", "section", "clause", "section_filter", "k", "e5_rank_all", "e5_sim", "in_top30",
              "rerank_rank", "rerank_score", "in_topk", "top1_id", "top1_page", "top1_score", "tokens_pair", "rerank_max_length",
              "truncated_rerank", "tokens_e5", "e5_max_seq_length", "truncated_e5", "text_head200", "error"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(result)
    print(f"저장: {out} ({len(result)}행)")
    for r in result:
        print(f"  {r['gold_id']} e5={r.get('e5_rank_all')} top30={r.get('in_top30')} rerank={r.get('rerank_rank')} topk={r.get('in_topk')} "
              f"tok_pair={r.get('tokens_pair')} | {r['query'][:30]}")
    if a.check_emb:
        check_emb(st)


if __name__ == "__main__":
    main()
