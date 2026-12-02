"""runs.md, runs/embcmp.log, runs/run13.log를 읽어 한 장짜리 현황 페이지(dashboard.html)를 만든다.
사용: python eval/make_dashboard.py  → rag/contest/dashboard.html (브라우저로 열기). 새 결과가 나오면 다시 실행.
대회 질문 250개는 읽지 않는다(자체 평가셋 점수와 로그만 사용).
"""
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLOAT = re.compile(r"\d\.\d{4}")


def read(p):
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def runs_table():
    rows = []
    for line in read(ROOT / "runs.md").splitlines():
        if not re.match(r"\|\s*run\d+", line):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 8:
            continue
        bu, td = FLOAT.search(c[3]), FLOAT.search(c[4])
        lb = FLOAT.search(c[5])
        rows.append({"run": c[0], "date": c[1], "desc": c[2], "bu": float(bu.group()) if bu else None,
                     "td": float(td.group()) if td else None, "lb": float(lb.group()) if lb else None,
                     "sub": c[6], "memo": c[7]})
    return rows


def bar(v, lo=0.5, hi=0.9, color="#4c78a8"):
    if v is None:
        return "<span class=na>-</span>"
    w = max(0, min(100, (v - lo) / (hi - lo) * 100))
    return f"<div class=bar><i style='width:{w:.0f}%;background:{color}'></i><b>{v:.4f}</b></div>"


def log_lines(name, key):
    return [l.strip() for l in read(ROOT / "runs" / name).splitlines() if key in l]


def main():
    rows = runs_table()
    best_bu = max((r["bu"] for r in rows if r["bu"]), default=None)
    best_td = max((r["td"] for r in rows if r["td"]), default=None)
    t = []
    for r in rows:
        mark = "sub" if "제출함" in r["sub"] else ""
        t.append(f"<tr class='{mark}'><td><b>{r['run']}</b><br><small>{r['date']}</small></td>"
                 f"<td class=d>{html.escape(r['desc'][:160])}</td>"
                 f"<td>{bar(r['bu'], color='#e45756' if r['bu'] == best_bu else '#4c78a8')}</td>"
                 f"<td>{bar(r['td'], color='#e45756' if r['td'] == best_td else '#4c78a8')}</td>"
                 f"<td>{'<b>%.4f</b>' % r['lb'] if r['lb'] else '-'}</td>"
                 f"<td>{html.escape(r['sub'][:40])}</td>"
                 f"<td class=d><details><summary>메모</summary>{html.escape(r['memo'])}</details></td></tr>")
    emb = "".join(f"<tr><td>{html.escape(l)}</td></tr>" for l in log_lines("embcmp.log", "포함률"))
    r13 = "".join(f"<tr><td>{html.escape(l)}</td></tr>" for l in log_lines("run13.log", "계산 완료") + log_lines("run13.log", "run13 "))
    r13 = r13 or "<tr><td>아직 결과 없음(계산 중이거나 실행 전)</td></tr>"
    out = f"""<!doctype html><html lang=ko><meta charset=utf-8><title>보험 약관 RAG 대회 현황</title>
<style>body{{font:14px/1.5 system-ui,'Malgun Gothic',sans-serif;margin:24px;max-width:1300px;color:#222}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:32px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:6px 8px;vertical-align:top;text-align:left}}th{{background:#f4f4f4}}
.bar{{position:relative;background:#eee;height:20px;min-width:140px}}.bar i{{display:block;height:100%}}
.bar b{{position:absolute;left:6px;top:1px;font-size:12px}}tr.sub{{background:#fff8e1}}.d{{max-width:420px;font-size:12px}}
.na{{color:#aaa}}small{{color:#777}}.box{{background:#f7f7f7;padding:10px 14px;border-left:4px solid #4c78a8}}
pre{{white-space:pre-wrap;font-size:12px}}</style>
<h1>보험 약관 RAG 대회 현황</h1>
<div class=box>리더보드: 제출 1회(run02) MRR@5 <b>0.7681</b> / Hit@1 0.7120 / Hit@5 0.8440, 2위. 1위 0.8583 / 0.8000 / 0.9400.<br>
빨간 막대 = 열 최고점. 노란 행 = 제출한 run. 막대 축은 0.5~0.9.</div>
<h2>run별 자체 평가 (MRR@5)</h2>
<table><tr><th>run<th>변경 내용<th>바텀업(80)<th>탑다운(25)<th>리더보드<th>제출<th>메모</tr>{''.join(t)}</table>
<h2>임베딩 모델 비교 (Top-30 정답 포함률, 재순위 없음)</h2><table>{emb}</table>
<p><small>bge-m3가 e5-small보다 모든 셋에서 같거나 높음(synth 0.860→0.938).</small></p>
<h2>run13: bge-m3 후보 + bge-reranker-v2-m3 재순위 (바텀업/탑다운/홀드아웃/탑다운2/synth, MRR/Hit1/Hit5)</h2><table>{r13}</table>
<h2>다음 할 일</h2><ul><li>run13 결과를 run10 filter와 비교</li><li>리랭커 교체(KURE-Reranker-nano 등), 리랭커 입력에 위계 접두어</li>
<li>겹침 청킹 + 청크 경계에 걸친 근거 평가셋(현재 평가셋은 경계 걸침 0문항)</li>
<li>제출 규칙 변경(+0.03 → 세 자체 셋 하락 없음) 승인 대기</li></ul>
</html>"""
    (ROOT / "dashboard.html").write_text(out, encoding="utf-8")
    print("dashboard.html 생성:", len(rows), "개 run")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
