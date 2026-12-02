"""원문 문장 덮기 실험(창 버전): 청크마다 만든 창 3개(center/before/after) 중 하나라도 1·2·3문장 구간을 70% 덮는 비율. 순위와 무관한 상한. 모델 없음."""
import random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import pymupdf
from eval.fill import _load, fill
from eval.judge import normalize
from eval.window_chunker import page_lines
from eval.windows import windows_of


def bg(t):
    t = normalize(t)
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def cov(g, pb):
    t = sum(g.values())
    return sum(min(c, pb[b]) for b, c in g.items()) / t if t else 0.0


chunks, _ = _load()
pages = page_lines(pymupdf.open(str(CONTEST / "policy.pdf")))
split = re.compile(r"(?<=[다요]\.)\s+")
S = [(pno, s[:400]) for pno, ls in enumerate(pages, 1) for s in split.split(re.sub(r"\s+", " ", " ".join(ls)).strip()) if len(normalize(s)) >= 15]
by_page = defaultdict(list)
for i, c in enumerate(chunks):
    by_page[int(c["page"])].append(i)
W = [windows_of(i) for i in range(len(chunks))]
BG = {"앞뒤 균등 채움(run45 본문)": [[bg(fill("", {"text": c["text"][:500], "page": c["page"]}, "both", None, True)["text"])] for c in chunks],
      "창: 청크 중심만": [[bg(w[0][1])] for w in W], "창: 앞으로 이동만": [[bg(w[1][1])] for w in W], "창: 뒤로 이동만": [[bg(w[2][1])] for w in W],
      "창 3개 중 하나라도": [[bg(t) for _, t in w] for w in W]}
for span in (1, 2, 3):
    random.seed(42 + span)
    idx = random.sample(range(len(S) - span), 1000)
    res = Counter()
    for i in idx:
        pg = S[i][0]
        g = bg(" ".join(s for _, s in S[i:i + span]))
        cand = [j for q in (pg - 1, pg, pg + 1) for j in by_page.get(q, [])]
        for m, bl in BG.items():
            res[m] += any(cov(g, b) >= 0.7 - 1e-12 for j in cand for b in bl[j])
    print(f"{span}문장: " + " | ".join(f"{m} {res[m] / 1000:.3f}" for m in BG))
