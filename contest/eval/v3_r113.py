"""run113: run106에서 5위 칸만 바꾼 안전망 파일(GPU 불필요). 1~4위는 run106과 같다.
 1) q001: run112와 같게 5위를 '제한 없이 본 nano 1위'로.
 2) 1위 passage의 원문 청크가 'docling → pymupdf4llm 포함률 0.9 미만' 17쪽에 있는 문항: 5위를 '1위 passage와 같은 구역의 docling 텍스트'로
    (docling 쪽 텍스트(그 쪽과 앞뒤 쪽)를 run106과 같게 정리(공백·ASCII 문장부호 제거)한 글자열에서, 1위 청크의 글자 2-gram을 가장 많이 담는 500자 창).
사용: python -m eval.v3_r113 --run run113   (먼저 ..\venv로 `python -m eval.docling_cmp parse`가 되어 있어야 한다)"""
import argparse
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval.clause_filter import detect_fuzzy
from eval.fill import clean_ext
from eval.judge import bigrams
from eval.v3_r75 import t_np
from eval.v3_wide import body_of, collect, write_sub

LOW = [11, 16, 25, 27, 29, 78, 81, 113, 149, 181, 194, 195, 196, 216, 217, 218, 231]  # eval.docling_cmp report의 docling → pymupdf4llm 0.9 미만 쪽


def docling_window(ci, dl):
    page = int(B.CHUNKS[ci]["page"])
    T = "".join(t_np(clean_ext(dl.get(str(p), ""))) for p in (page - 1, page, page + 1))
    own = bigrams(t_np(clean_ext(B.CHUNKS[ci]["text"][:500])))
    tot = sum(own.values()) or 1
    best, at = -1.0, 0
    for s in range(0, max(1, len(T) - 500), 10):
        w = bigrams(T[s:s + 500])
        c = sum(min(n, w[k]) for k, n in own.items()) / tot
        if c > best:
            best, at = c, s
    return T[at:at + 500], best


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()
dl = json.loads((HERE / "docling_pages.json").read_text(encoding="utf-8"))
C = collect("contest")
new5, kinds = {}, {}
for r in C:
    if r["src"][0] is not None and int(B.CHUNKS[r["src"][0]]["page"]) in LOW:
        text, cov = docling_window(r["src"][0], dl)
        if len(text) >= 100:
            new5[r["key"]], kinds[r["key"]] = text, f"docling 구역(1위 청크 2-gram 포함률 {cov:.2f}, {B.CHUNKS[r['src'][0]]['page']}쪽)"
    if detect_fuzzy(r["q"]):
        free1 = max(r["rows"], key=lambda p: p["score"])
        if free1["ci"] not in r["src"]:
            new5[r["key"]], kinds[r["key"]] = body_of(free1["ci"], 0)["text"], "제한 없이 본 nano 1위"
for k, v in kinds.items():
    print(" ", k, v)
print(f"5위가 바뀌는 문항 {len(new5)}개 (docling 구역 {sum('docling' in v for v in kinds.values())}, 제한 없는 nano 1위 {sum('nano' in v for v in kinds.values())})")
write_sub(a.run, C, lambda r, c: (c[:4] + [new5[r["key"]]]) if r["key"] in new5 else c, "5위 칸 안전망: q001은 제한 없이 본 nano 1위, 1위 청크가 파서 차이 큰 17쪽에 있는 문항은 같은 구역의 docling 텍스트")
