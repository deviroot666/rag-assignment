"""상담 요약 API 점검: 서버(포트 8100)가 떠 있어야 한다. 3턴 대화 후 /api/summary 결과를 출력한다."""
import json
import sys
import urllib.request
from http.cookiejar import CookieJar

op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
BASE = "http://127.0.0.1:8100"


def post(path, body=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    return op.open(req, timeout=120).read().decode()


post("/api/start", {"customer_id": "C001"})
for q in ["임플란트 보장돼요?", "그럼 크라운은 연간 몇 개까지예요?", "오늘 날씨 어때요?"]:
    post("/api/chat", {"message": q})
    print("질문:", q)
try:
    out = json.loads(post("/api/summary"))
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}, ensure_ascii=False, indent=1))
except Exception as e:
    sys.exit(f"실패: {e}")
try:
    post("/api/start", {"customer_id": "C001"}); post("/api/summary")
except urllib.error.HTTPError as e:
    print("빈 대화 요약 ->", e.code)

# 고객 안내 멘트 점검
post("/api/start", {"customer_id": "C001"})
try:
    post("/api/script", {})
except urllib.error.HTTPError as e:
    print("빈 대화 멘트 ->", e.code)
for q in ["크라운 치료는 연간 몇 개까지예요?", "오늘 날씨 어때요?"]:
    post("/api/chat", {"message": q})
out = json.loads(post("/api/script", {}))
print(json.dumps({k: v for k, v in out.items() if k != "trace"}, ensure_ascii=False, indent=1))
