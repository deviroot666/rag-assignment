"""Hit@5 손실 진단(호출 없음, 수정 없음). 기준 구성: run35 순위(bge-m3 N=100 → KURE+접두어 → 특약 제한) + 앞쪽 채움(run39와 같은 구성).
1) 자체 셋 Hit@5 실패 원인 분류  2) gold_text 위치·표 여부 분포  3) 표·별첨 5쪽 파싱 비교  4) 앞쪽 채움 후 '덮는 passage 없음' 수
+ 원문(PDF 텍스트) 문장 구간을 passage 하나가 70% 덮는 비율(대회 정답이 원문에서 만들어졌을 때의 상한 추정).
실행: .venv/Scripts/python.exe -m eval.hit5_diag   (pymupdf가 .venv에 있음)
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_acc import load_sections  # noqa: E402
from eval.clause_filter import detect_fuzzy, rerank_filtered  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import _load, fill  # noqa: E402
from eval.judge import bigrams, coverage, is_correct, normalize  # noqa: E402

SETS = {"바텀업": "eval_set.json", "탑다운": "eval_set_topdown.json", "홀드아웃": "eval_set_holdout.json",
        "탑다운2": "eval_set_topdown2.json", "synth": "eval_set_synth.json"}
SECS = load_sections()
KIND = {"front": "앞부분(안내·요약)", "main": "주계약(보통약관)", "special": "특약", "appendix": "별첨·분류표"}
chunks, pos = _load()
ranges = load_clause_ranges()
data = json.loads((CONTEST / "runs/run35/rerank_cache.json").read_text(encoding="utf-8"))
sets = {n: json.loads((HERE / f).read_text(encoding="utf-8")) for n, f in SETS.items()}


def kind_of(page):
    return next((KIND[k] for _, k, lo, hi in SECS if lo <= int(page) <= hi), "?")


def is_table(text):
    return sum(1 for ln in text.split("\n") if ln.strip().startswith("|")) >= 2 or "<br>" in text


def bg_of(text):
    t = normalize(text)
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def cov_bg(g, pb):
    t = sum(g.values())
    return sum(min(c, pb[b]) for b, c in g.items()) / t if t else 0.0


RAW = [{"text": c["text"][:500], "page": c["page"]} for c in chunks]
FRONT = [fill("", p, "front") for p in RAW]
GOLD_CHUNK = {}


def gold_chunk(it):
    key = it["gold_text"]
    if key not in GOLD_CHUNK:
        GOLD_CHUNK[key] = max(range(len(chunks)), key=lambda i: coverage(key, chunks[i]["text"]))
    return GOLD_CHUNK[key]


print("## 1. Hit@5 실패 원인 (기준: KURE N=100 순위 + 앞쪽 채움)")
rows_out, tot = [], Counter()
for name, items in sets.items():
    for it, rows in zip(items, data[name]):
        od = rerank_filtered(it["question"], rows, len(rows), k=len(rows), detector=detect_fuzzy)
        new5 = [fill(it["question"], p, "front") for p in od[:5]]
        tot[name + "_n"] += 1
        if any(passage_ok(it, p, ranges) for p in new5):
            continue
        cover_raw = sum(passage_ok(it, p, ranges) for p in RAW)
        cover_front = sum(passage_ok(it, p, ranges) for p in FRONT)
        rank = next((i + 1 for i, p in enumerate(od) if passage_ok(it, fill("", p, "front"), ranges)), None)
        other_clause = any(is_correct(it["gold_text"], p["text"]) and not passage_ok(it, p, ranges) for p in new5)
        table = is_table(it["gold_text"]) or is_table(chunks[gold_chunk(it)]["text"])
        kind = kind_of(it["page"])
        cat = "a" if not cover_front else "c" if other_clause else "b"
        rows_out.append(dict(set=name, qid=it["qid"], cat=cat, rank=rank, cover_raw=cover_raw, cover_front=cover_front, other_clause=other_clause,
                             table=table, kind=kind, special=it.get("special_clause"), detected=bool(detect_fuzzy(it["question"])), q=it["question"][:60]))
        tot[name] += 1
for r in rows_out:
    print(f" {r['set']} {r['qid']} 분류={r['cat']} 정답 순위={r['rank']} 덮는 청크(원문/채움)={r['cover_raw']}/{r['cover_front']} 다른특약사본={r['other_clause']}"
          f" 표={r['table']} 구간={r['kind']} 특약라벨={r['special']} 질문특약감지={r['detected']} | {r['q']}")
print(" 세트별 Hit@5 실패:", {n: f"{tot[n]}/{tot[n + '_n']}" for n in SETS})
print(" 분류 합계 (a 덮는 청크 없음 / b 6위 이하 / c 다른 특약 사본):", dict(Counter(r["cat"] for r in rows_out)),
      "| 그중 (d) 표·별첨:", sum(r["table"] or r["kind"] == KIND["appendix"] for r in rows_out))

print("\n## 2. gold_text 위치·표 여부 분포 (평가셋별)")
for name, items in sets.items():
    k, t = Counter(), 0
    for it in items:
        k[kind_of(it["page"])] += 1
        t += is_table(it["gold_text"]) or is_table(chunks[gold_chunk(it)]["text"])
    n = len(items)
    print(f" {name} n={n}: " + " / ".join(f"{v} {k[v]}({k[v] / n:.0%})" for v in KIND.values()) + f" | 표 구간 {t}({t / n:.0%})")
ck = Counter(kind_of(c["page"]) for c in chunks)
print(" 참고: 청크 772개의 구간 비율 " + " / ".join(f"{v} {ck[v] / len(chunks):.0%}" for v in KIND.values())
      + f" | 표 청크 {sum(is_table(c['text']) for c in chunks) / len(chunks):.0%}")

print("\n## 4. 앞쪽 채움 후에도 정답을 70% 덮는 passage가 없는 문항 (자체 셋 전체)")
for name, items in sets.items():
    a0 = sum(not any(passage_ok(it, p, ranges) for p in RAW) for it in items)
    a1 = sum(not any(passage_ok(it, p, ranges) for p in FRONT) for it in items)
    print(f" {name}: 원문 청크 {a0} → 앞쪽 채움 {a1} (n={len(items)})")

# 원문(PDF) 기준 상한과 파싱 비교
import pymupdf  # noqa: E402
from eval.window_chunker import page_lines  # noqa: E402

doc = pymupdf.open(str(CONTEST / "policy.pdf"))
pages = page_lines(doc)
SPLIT = re.compile(r"(?<=[다요]\.)\s+")
S = []
for pno, ls in enumerate(pages, 1):
    for s in SPLIT.split(re.sub(r"\s+", " ", " ".join(ls)).strip()):
        if len(normalize(s)) >= 15:
            S.append((pno, s[:400]))
by_page = defaultdict(list)
for i, c in enumerate(chunks):
    by_page[int(c["page"])].append(i)
BG = {"원문 청크": [bg_of(p["text"]) for p in RAW], "앞쪽 채움": [bg_of(p["text"]) for p in FRONT],
      "뒤쪽 채움": [bg_of(fill("", p, "back")["text"]) for p in RAW], "앞뒤 균등": [bg_of(fill("", p, "both")["text"]) for p in RAW]}
print("\n## 4-보충. 원문(PDF 텍스트) 문장 구간을 passage 하나가 70% 덮는 비율 (대회 정답이 원문 문장일 때의 상한 추정, 구간 500개 표본)")
random.seed(42)
for span in (1, 2, 3):
    idx = random.sample(range(len(S) - span), 500)
    res = {m: Counter() for m in BG}
    cnt = Counter()
    for i in idx:
        pg = S[i][0]
        g = bg_of(" ".join(s for _, s in S[i:i + span]))
        cand = [j for q in (pg - 1, pg, pg + 1) for j in by_page.get(q, [])]
        k = kind_of(pg)
        cnt[k] += 1
        for m, bl in BG.items():
            ok = any(cov_bg(g, bl[j]) >= 0.7 for j in cand)
            res[m]["all"] += ok
            res[m][k] += ok
    print(f" {span}문장 구간: " + " | ".join(f"{m} {res[m]['all'] / 500:.3f}" for m in BG))
    print("   구간별(원문 청크 → 앞쪽 채움): " + " / ".join(
        f"{k} {res['원문 청크'][k] / cnt[k]:.2f}→{res['앞쪽 채움'][k] / cnt[k]:.2f} (n={cnt[k]})" for k in KIND.values() if cnt[k]))

print("\n## 3. 표·별첨 5쪽 파싱 비교 (원문 = pymupdf 텍스트 줄, 파싱 = 앞뒤 쪽 포함 청크 본문)")


def clean(t):
    return re.sub(r"<br>|\||#|\*\*|---", "", t)


for pg in (19, 44, 79, 265, 288):
    raw_lines = [ln for ln in pages[pg - 1] if len(normalize(ln)) >= 6]
    parsed = "\n".join(chunks[i]["text"] for i in by_page.get(pg, []))
    near = "\n".join(chunks[i]["text"] for q in (pg - 1, pg, pg + 1) for i in by_page.get(q, []))
    n_as, n_cl = normalize(near), normalize(clean(near))
    hit_as = [normalize(ln) in n_as for ln in raw_lines]
    hit_cl = [normalize(ln) in n_cl for ln in raw_lines]
    g = bg_of("\n".join(raw_lines))
    posn = [n_cl.find(normalize(ln)) for ln, h in zip(raw_lines, hit_cl) if h]
    inv = sum(1 for a, b in zip(posn, posn[1:]) if b < a)
    miss = [ln for ln, h in zip(raw_lines, hit_cl) if not h]
    print(f" {pg}쪽({kind_of(pg)}) 원문 줄 {len(raw_lines)} | 줄이 그대로 있음 {sum(hit_as) / len(raw_lines):.0%} → 기호 제거 후 {sum(hit_cl) / len(raw_lines):.0%}"
          f" | 원문 2-gram 포함률 {cov_bg(g, bg_of(near)):.2f} → 제거 후 {cov_bg(g, bg_of(clean(near))):.2f}"
          f" | 그 쪽 청크의 <br> {parsed.count('<br>')}개, 세로줄 {parsed.count('|')}개 | 줄 순서 역전 {inv}/{max(1, len(posn) - 1)} | 제거 후에도 못 찾은 줄 {len(miss)}")
    for ln in miss[:2]:
        print(f"    못 찾은 줄 예: {ln[:70]!r}")
