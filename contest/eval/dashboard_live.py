"""실시간 대회 현황 대시보드 서버.
사용: python eval/dashboard_live.py [포트]  → http://127.0.0.1:8765 (5초마다 자동 갱신)
읽는 것: runs.md, runs/run*.log, daily_log/최신.md. 대회 질문 250개는 읽지 않는다.
보이는 것: (1) 실행 중인 run 진행 상태 (2) 단계·규칙 체크와 제출 후보 판정 (3) run별 점수 추이 그래프.
"""
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_dashboard import ROOT, runs_table, read  # noqa: E402

SETS = ["바텀업", "탑다운", "홀드아웃", "탑다운2", "synth"]
# 직전 제출 run10(filter)의 자체 점수(MRR@5). 후보 판정 기준선.
BASE_RUN = "run10"
BASE = {"바텀업": 0.8754, "탑다운": 0.8933, "홀드아웃": 0.8950, "탑다운2": 0.8375, "synth": 0.7533}
LEADERBOARD = {"run02": 0.7681, "run10": 0.7683}
RESULT = re.compile(r"^(run\d+) (\w+)([^|]*)\|(.*)$")
RUNNING_SEC = 180  # 로그가 이 시간 안에 갱신됐으면 실행 중으로 본다


def parse_log_results(path):
    """로그의 결과 줄 → {변형: {셋: [MRR, Hit1, Hit5]}}. 같은 변형이 여러 번이면 마지막 값."""
    out = {}
    # self_eval 형식: "바텀업: MRR@5 0.8504 | Hit@1 0.7625 | Hit@5 0.9625 (n=80, ...)"
    SELF = re.compile(r"^(\S+): MRR@5 (\d\.\d+) \| Hit@1 (\d\.\d+) \| Hit@5 (\d\.\d+)")
    selfv = {}
    for line in read(path).splitlines():
        s = SELF.match(line.strip())
        if s and s.group(1) in SETS:
            selfv[s.group(1)] = [float(s.group(2)), float(s.group(3)), float(s.group(4))]
    if selfv:
        out["원문"] = selfv
    # 변형 비교 형식: "가중합 path a=0.5 | 바텀업 0.900/0.938/0.988/1.000 mrr0.734 | 탑다운 ..." (Hit@1/3/5/10 + mrr)
    HITS = re.compile(r"^(\d\.\d+)/(\d\.\d+)/(\d\.\d+)/(\d\.\d+) mrr(\d\.\d+)$")
    for line in read(path).splitlines():
        line = line.strip()
        if "|" in line and not RESULT.match(line) and "%|" not in line:
            name, *parts = [x.strip() for x in line.split("|")]
            vals = {}
            for part in parts:
                k, _, rest = part.partition(" ")
                h = HITS.match(rest.strip())
                if k in SETS and h:
                    vals[k] = [float(h.group(5)), float(h.group(1)), float(h.group(3))]
            if vals and name:
                out[re.sub(r"\s+", " ", name)] = vals
            continue
    for line in read(path).splitlines():
        m = RESULT.match(line.strip())
        if not m or "바텀업" not in line:
            continue
        variant = m.group(2) + (m.group(3).strip() and " " + m.group(3).strip().split("|")[0])
        vals = {}
        for part in m.group(4).split("|"):
            p = part.strip().split(" ")
            if len(p) == 2 and p[0] in SETS:
                nums = [float(x) for x in p[1].split("/") if re.match(r"^\d\.\d+$", x)]
                if nums:
                    vals[p[0]] = nums
        if vals:
            out[variant.strip()] = vals
    return out


def best_variant(variants):
    """대표 변형: fuzzy > filter > 그 외 중 첫 번째."""
    for key in variants:
        if key.startswith("fuzzy"):
            return key
    for key in variants:
        if key.startswith("filter"):
            return key
    return next(iter(variants), None)


def last_status(path):
    """로그 끝에서 읽을 만한 상태 한 줄과 진행률(%)을 뽑는다."""
    raw = read(path)
    tail = raw[-6000:]
    pct = None
    for m in re.finditer(r"(\d{1,3})%\|", tail):
        pct = int(m.group(1))
    lines = [x.strip() for x in re.split(r"[\r\n]+", tail) if x.strip() and "%|" not in x and "Warning" not in x]
    return (lines[-1] if lines else ""), pct


def live_runs():
    now = time.time()
    res = []
    for p in sorted((ROOT / "runs").glob("run*.log"), key=lambda x: int(re.search(r"\d+", x.stem).group())):
        age = now - p.stat().st_mtime
        results = parse_log_results(p)
        status, pct = last_status(p)
        res.append({"run": p.stem, "running": age < RUNNING_SEC, "age": int(age), "status": status[:140],
                    "pct": pct, "results": results, "done": bool(results) and age >= RUNNING_SEC,
                    # 평가 지표는 없지만 "완료" 줄로 끝난 로그(예: 문서 확장)
                    "finished": not results and age >= RUNNING_SEC and "완료" in status,
                    # 결과도 완료 표시도 없이 멈춘 로그(중단/크래시 의심)
                    "stalled": not results and age >= RUNNING_SEC and "완료" not in status})
    return res


def build():
    rows = runs_table()
    logs = live_runs()
    series = {}  # run → {셋: MRR}
    for r in rows:
        series.setdefault(r["run"], {})
        if r["bu"]:
            series[r["run"]]["바텀업"] = r["bu"]
        if r["td"]:
            series[r["run"]]["탑다운"] = r["td"]
    for lg in logs:
        v = best_variant(lg["results"])
        if v:
            series.setdefault(lg["run"], {}).update({k: x[0] for k, x in lg["results"][v].items()})
            lg["best"] = v
    for k, v in BASE.items():  # run10은 로그가 없어 기준선으로 채움
        series.setdefault(BASE_RUN, {}).setdefault(k, v)
    order = sorted(series, key=lambda x: int(x[3:]))
    # 제출 후보 판정 (런별)
    cand = []
    for run in order:
        s = series[run]
        if run in ("run01", BASE_RUN) or not all(k in s for k in ("바텀업", "탑다운")):
            continue
        d = {k: round(s[k] - BASE[k], 4) for k in SETS if k in s}
        old = d.get("바텀업", -1) >= 0.03 and d.get("탑다운", -1) >= 0.03
        keys = [k for k in ("바텀업", "홀드아웃", "synth") if k in d]
        new_ok = bool(keys) and all(d[k] >= 0 for k in keys) and any(d[k] > 0 for k in keys)
        cand.append({"run": run, "diff": d, "old_rule": old, "new_rule": new_ok})
    # 데일리 로그 최신: 결정 대기, 지킬 것
    notes = {}
    logs_md = sorted((ROOT / "daily_log").glob("*.md"))
    if logs_md:
        txt = read(logs_md[-1])
        for title in ("결정 대기", "지킬 것"):
            m = re.search(rf"### {title}[^\n]*\n(.*?)(?=\n### |\Z)", txt, re.S)
            notes[title] = m.group(1).strip() if m else ""
        notes["file"] = logs_md[-1].name
    return {"now": time.strftime("%H:%M:%S"), "rows": rows, "logs": logs, "series": series, "order": order,
            "cand": cand, "base": BASE, "base_run": BASE_RUN, "leaderboard": LEADERBOARD, "notes": notes,
            "sets": SETS}


PAGE = (Path(__file__).parent / "dashboard_live.html")


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/data.json"):
            body, ctype = json.dumps(build(), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
        else:
            body, ctype = PAGE.read_bytes(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"대시보드: http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
