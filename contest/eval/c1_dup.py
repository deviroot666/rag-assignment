"""C1 채움 중복 점검(CPU, 수정 없음): 제출 passage 안에 20자 이상 같은 구절이 두 번 나오는지, 이웃 청크 겹침 제거가 얼마나 실패하는지 본다."""
import json, re, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.fill import _load, _overlap

N = 20


def dup_chars(t):
    """t 안에서 앞에 이미 나온 N자 구절이 (겹치지 않게) 다시 나오는 글자 수."""
    seen, mark = {}, [False] * len(t)
    for i in range(len(t) - N + 1):
        g = t[i:i + N]
        j = seen.get(g)
        if j is None:
            seen[g] = i
        elif j <= i - N:
            for k in range(i, i + N):
                mark[k] = True
    return sum(mark)


for run in sys.argv[1:] or ["run54"]:
    f = CONTEST / "runs" / run / ("submission.json" if (CONTEST / "runs" / run / "submission.json").exists() else f"submission_{run}.json")
    sub = json.loads(f.read_text(encoding="utf-8"))["results"]
    T = [c for r in sub for c in r["contexts"]]
    d = [dup_chars(t) for t in T]
    has = [x for x in d if x > 0]
    print(f"{run}: passage {len(T)}개 중 {N}자 이상 같은 구절이 두 번 나오는 것 {len(has)}개 ({len(has) / len(T):.1%}) | 중복 글자 수 평균(해당 passage) {statistics.mean(has) if has else 0:.0f}자, 중앙값 {statistics.median(has) if has else 0:.0f}, 최대 {max(d)} | 전체 평균 길이 {statistics.mean(map(len, T)):.0f}자, 평균 고유 글자 수 {statistics.mean(len(t) - x for t, x in zip(T, d)):.0f}자")
    ex = max(zip(d, T))[1]
    m = None
    seen = {}
    for i in range(len(ex) - N + 1):
        g = ex[i:i + N]
        if g in seen and seen[g] <= i - N:
            m = (seen[g], i)
            break
        seen.setdefault(g, i)
    if m:
        print(f"  예: 위치 {m[0]}와 {m[1]}에 같은 구절 {ex[m[1]:m[1] + 60]!r}")
chunks, _ = _load()
ws = lambda t: re.sub(r"\s+", "", t)
same_page = fail = noov = 0
gaps = []
for a, b in zip(chunks, chunks[1:]):
    k = _overlap(a["text"], b["text"])
    # 공백을 무시하고 본 실제 겹침
    na, nb = ws(a["text"]), ws(b["text"])
    real = next((n for n in range(min(len(na), len(nb), 200), 9, -1) if na[-n:] == nb[:n]), 0)
    if a["page"] == b["page"]:
        same_page += 1
        if k == 0 and real > 0:
            fail += 1
            gaps.append(real)
        if k == 0 and real == 0:
            noov += 1
print(f"이웃 청크 쌍(같은 쪽) {same_page}개: 겹침을 찾아 한 번만 넣는 쌍 {same_page - fail - noov}, 실제로는 겹치는데(공백 무시) 못 찾아 두 번 들어가는 쌍 {fail} (평균 {statistics.mean(gaps) if gaps else 0:.0f}자), 겹침이 없는 쌍 {noov}")
