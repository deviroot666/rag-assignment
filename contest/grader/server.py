"""자체 채점 사이트 (로컬 전용, 표준 라이브러리만 사용).

실행 (contest 폴더에서):  python -m grader.server [--port 8765]
- 채점 판정은 eval/evaluate.py · eval/judge.py를 그대로 import해서 CLI와 점수가 같다.
- 입력 1: submission 형식 결과 json 업로드 ({"results":[{"id": 평가셋 qid, "contexts": [...]}]})
- 입력 2: 검색기("모듈:함수")를 서버가 직접 돌려 채점 (백그라운드, 한 번에 하나)
- 127.0.0.1에만 바인딩. 대회 질문 파일은 다루지 않고 자체 평가셋만 쓴다.
"""
import argparse
import importlib
import json
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from eval import evaluate as ev  # noqa: E402

SETS = {  # 화면 이름 -> 평가셋 파일
    "바텀업": "eval_set.json",
    "탑다운": "eval_set_topdown.json",
    "홀드아웃": "eval_set_holdout.json",
    "탑다운2": "eval_set_topdown2.json",
    "합성": "eval_set_synth.json",
}
DEFAULT_SETS = ["바텀업", "탑다운", "홀드아웃", "탑다운2"]
CAND_SETS = ("바텀업", "탑다운")  # 제출 후보 조건 대상
MARGIN = 0.03
RETRIEVERS = [  # 모듈:함수 (eval/ 안의 검색기)
    "eval.baseline_retriever:search_many", "eval.rerank_retriever:search_many",
    "eval.hybrid_retriever:search_many", "eval.clause_retriever:search_many",
    "eval.rerank_hybrid_retriever:search_many", "eval.rerank_ext_retriever:search_many",
    "eval.rerank_section_retriever:search_many", "eval.run10_retriever:search_many",
]

_clause = ev.load_clause_ranges()
_t2p = ev.load_text_to_page()
_sets_cache = {}
JOB = {"state": "idle", "log": [], "name": None}
_lock = threading.Lock()


def load_set(name):
    if name not in _sets_cache:
        _sets_cache[name] = json.loads((ROOT / "eval" / SETS[name]).read_text(encoding="utf-8"))
    return _sets_cache[name]


def safe_name(s):
    s = re.sub(r"[^0-9A-Za-z가-힣_.-]", "_", s or "").strip("._")
    return s[:60] or time.strftime("run_%m%d_%H%M%S")


def grade(name, desc, get, sets):
    """get(items) -> (채점할 items, 질문별 passage 리스트). 채점 후 data/<name>.json 저장."""
    out = {"name": name, "desc": desc, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "summary": {}, "details": {}, "retrieved": {}}
    for sname in sets:
        items, raw = get(load_set(sname))
        if not items:
            continue
        retrieved = ev.normalize_retrieved(raw, _t2p)
        metrics, details = ev.evaluate(items, retrieved, _clause)
        out["summary"][sname] = metrics
        out["details"][sname] = details
        out["retrieved"][sname] = {d["qid"]: [{"page": p["page"], "text": p["text"]} for p in row]
                                   for d, row in zip(details, retrieved)}
    (DATA / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def log(msg):
    JOB["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
    JOB["log"] = JOB["log"][-200:]


def run_retriever(name, spec, sets):
    try:
        mod, fn = spec.split(":")
        search = getattr(importlib.import_module(mod), fn)

        def get(items):
            log(f"검색 중: {len(items)}문항")
            return items, search([i["question"] for i in items], k=ev.K)

        grade(name, f"검색기 {spec}", get, sets)
        log("완료")
        JOB["state"] = "done"
    except Exception:
        log(traceback.format_exc())
        JOB["state"] = "error"


def list_runs():
    runs = []
    for f in sorted(DATA.glob("*.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(f.read_text(encoding="utf-8"))
        runs.append({k: d[k] for k in ("name", "desc", "created", "summary")})
    return runs


def load_run(name):
    return json.loads((DATA / f"{safe_name(name)}.json").read_text(encoding="utf-8"))


def compare(prev, new):
    p, n, ok, rows = load_run(prev), load_run(new), True, []
    for s in CAND_SETS:
        if s not in p["summary"] or s not in n["summary"]:
            rows.append({"set": s, "missing": True})
            ok = False
            continue
        a, b = p["summary"][s], n["summary"][s]
        d = b["MRR@5"] - a["MRR@5"]
        ok &= d >= MARGIN - 1e-12
        rows.append({"set": s, "prev": a, "new": b, "delta": d})
    changes = {}  # 질문별 순위 변화
    for s in n["details"]:
        if s in p["details"]:
            pr = {d["qid"]: d["rank"] for d in p["details"][s]}
            changes[s] = [{"qid": d["qid"], "question": d["question"], "prev": pr.get(d["qid"]), "new": d["rank"]}
                          for d in n["details"][s] if d["qid"] in pr and pr[d["qid"]] != d["rank"]]
    return {"candidate": ok, "margin": MARGIN, "rows": rows, "changes": changes}


def gold_info(sname, qid):
    return next((it for it in load_set(sname) if it["qid"] == qid), None)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send((HERE / "index.html").read_bytes(), ctype="text/html")
            if u.path == "/live":
                return self.send((ROOT / "eval" / "dashboard_live.html").read_bytes(), ctype="text/html")
            if u.path == "/data.json":
                from eval import dashboard_live  # 실시간 현황 데이터 (runs.md, 로그 읽기만)
                return self.send(dashboard_live.build())
            if u.path == "/api/meta":
                return self.send({"sets": {k: len(load_set(k)) for k in SETS}, "default_sets": DEFAULT_SETS,
                                  "retrievers": RETRIEVERS, "margin": MARGIN})
            if u.path == "/api/runs":
                return self.send(list_runs())
            if u.path == "/api/run":
                d = load_run(q["name"])
                d.pop("retrieved")
                return self.send(d)
            if u.path == "/api/question":
                d = load_run(q["name"])
                det = next(x for x in d["details"][q["set"]] if x["qid"] == q["qid"])
                return self.send({"gold": gold_info(q["set"], q["qid"]), "detail": det,
                                  "retrieved": d["retrieved"][q["set"]][q["qid"]]})
            if u.path == "/api/compare":
                return self.send(compare(q["prev"], q["new"]))
            if u.path == "/api/job":
                return self.send(JOB)
            self.send({"error": "not found"}, 404)
        except Exception as e:
            self.send({"error": repr(e)}, 400)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/upload":
                data = json.loads(self.body().decode("utf-8"))
                res = {r["id"]: r["contexts"] for r in data["results"]}
                name = safe_name(q.get("name"))

                def get(items):
                    its = [i for i in items if i["qid"] in res]
                    return its, [res[i["qid"]] for i in its]

                out = grade(name, q.get("desc") or "업로드", get, list(SETS))
                if not out["summary"]:
                    (DATA / f"{name}.json").unlink()
                    return self.send({"error": "평가셋 qid(bu001, td01 등)와 맞는 id가 없음"}, 400)
                return self.send({"name": name, "summary": out["summary"]})
            if u.path == "/api/run":
                d = json.loads(self.body().decode("utf-8"))
                if d["retriever"] not in RETRIEVERS:
                    return self.send({"error": "허용되지 않은 검색기"}, 400)
                with _lock:
                    if JOB["state"] == "running":
                        return self.send({"error": "이미 실행 중"}, 409)
                    JOB.update(state="running", log=[], name=safe_name(d.get("name")))
                threading.Thread(target=run_retriever,
                                 args=(JOB["name"], d["retriever"], d.get("sets") or DEFAULT_SETS),
                                 daemon=True).start()
                return self.send({"name": JOB["name"]})
            self.send({"error": "not found"}, 404)
        except Exception as e:
            self.send({"error": repr(e)}, 400)

    def do_DELETE(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        f = DATA / f"{safe_name(q.get('name'))}.json"
        if f.exists():
            f.unlink()
        self.send({"ok": True})


INBOX = HERE / "inbox"


def watch_inbox():
    """grader/inbox/*.json (submission 형식)을 3초마다 확인해 자동 채점하고 inbox/done으로 옮긴다."""
    (INBOX / "done").mkdir(parents=True, exist_ok=True)
    while True:
        for f in sorted(INBOX.glob("*.json")):
            try:
                if time.time() - f.stat().st_mtime < 2:  # 쓰는 중일 수 있다
                    continue
                data = json.loads(f.read_text(encoding="utf-8"))
                res = {r["id"]: r["contexts"] for r in data["results"]}
                out = grade(safe_name(f.stem), "inbox 자동",
                            lambda items: ([i for i in items if i["qid"] in res],
                                           [res[i["qid"]] for i in items if i["qid"] in res]), list(SETS))
                if not out["summary"]:
                    (DATA / f"{safe_name(f.stem)}.json").unlink()
                    raise ValueError("평가셋 qid와 맞는 id 없음")
                f.replace(INBOX / "done" / f.name)
            except Exception as e:
                print(f"inbox 실패 {f.name}: {e!r}", flush=True)
                f.replace(INBOX / "done" / (f.name + ".fail"))
        time.sleep(3)


def main():
    threading.Thread(target=watch_inbox, daemon=True).start()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
