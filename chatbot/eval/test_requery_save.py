"""재검색(질의 변경)과 요약 저장 점검: 서버(8100)가 떠 있어야 한다."""
import json
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
B = "http://127.0.0.1:8100"


def post(path, body=None):
    req = urllib.request.Request(B + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    return op.open(req, timeout=180).read().decode()


d = Path(__file__).resolve().parent.parent / "data" / "summaries"
before = set(d.glob("*.json")) if d.exists() else set()
post("/api/start", {"customer_id": "C001"})
raw = post("/api/chat", {"message": "골절로 입원하면 입원비 나와요?"})
res = json.loads(raw.split("event: result")[1].split("data: ", 1)[1].strip())
print("상태:", res["status"], "| 도구:", [(c["args"].get("query"), c.get("retry", False)) for c in res["tool_calls"]])
print("단계:", [t["stage"] for t in res["trace"]])
post("/api/chat", {"message": "크라운 치료는 연간 몇 개까지예요?"})
out = json.loads(post("/api/summary"))
print("요약 저장:", out["saved"])
post("/api/chat", {"message": "임플란트도 보장돼요?"})
post("/api/start", {"customer_id": "C001"})  # 종료 시 자동 요약·저장
import time
time.sleep(25)
after = set(d.glob("*.json"))
print("새 파일 수:", len(after - before))
