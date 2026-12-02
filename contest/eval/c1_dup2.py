"""C1 보충: 중복이 채움 때문인지(이웃 청크를 붙이면서 생김) 원문 자체의 반복인지 가른다. CPU, 수정 없음."""
import json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.c1_dup import dup_chars
from eval.fill import _load, _sides, clean_ext, fill
from eval.windows import _doc, window_at
chunks, pos = _load()
st = _doc()
rows = []
for i, c in enumerate(chunks):
    p = {"text": c["text"][:500], "page": c["page"]}
    cur = clean_ext(c["text"]).strip()
    filled = fill("", p, "both", None, "ext")["text"]
    s, e = st["spans"][i]
    # 같은 범위를 연속 원문에서 자른 것(채움 길이만큼 앞뒤로): 원문 자체의 반복만 남는다
    mid = (s + e) // 2
    contig = window_at(mid, 0, len(st["doc"]))
    rows.append((dup_chars(cur), dup_chars(filled), dup_chars(contig), len(filled), len(contig)))
n = len(rows)
print(f"청크 {n}개: 20자 이상 반복이 있는 수 — 청크 본문만 {sum(r[0] > 0 for r in rows)}, 채운 passage {sum(r[1] > 0 for r in rows)}, 같은 위치의 연속 원문 500자 {sum(r[2] > 0 for r in rows)}")
print(f"평균 반복 글자 수 — 청크 본문 {statistics.mean(r[0] for r in rows):.1f}, 채운 passage {statistics.mean(r[1] for r in rows):.1f}, 연속 원문 {statistics.mean(r[2] for r in rows):.1f}")
more = [i for i, r in enumerate(rows) if r[1] > r[2] + 15]
print(f"채운 passage가 연속 원문보다 반복이 15자 이상 많은 청크(채움이 만든 중복 의심): {len(more)}개")
for i in more[:3]:
    pv, cu, nx = _sides(i)
    print(f"  청크 {chunks[i]['id']} p{chunks[i]['page']}: 반복 {rows[i][1]} vs 연속 원문 {rows[i][2]} | 앞 청크와 겹침 제거 후 앞글 끝 {pv[-40:]!r} | 본문 시작 {cu[:40]!r}")
