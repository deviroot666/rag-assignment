"""채점 사이트(8765)로 결과를 자동 전송한다. 서버가 꺼져 있으면 조용히 건너뛴다.

사용: from grader.push import push; push("run24", {"바텀업": items_and_retrieved, ...})
 - sets: {평가셋 이름: [(qid, [passage 텍스트, ...]), ...]}
"""
import json
import re
import urllib.parse
import urllib.request

URL = "http://127.0.0.1:8765"


def push(name, rows, desc="자동 전송", timeout=60):
    results = [{"id": qid, "contexts": ctx} for qid, ctx in rows]
    body = json.dumps({"results": results}, ensure_ascii=False).encode("utf-8")
    q = urllib.parse.urlencode({"name": re.sub(r"[^0-9A-Za-z가-힣_.-]", "_", name), "desc": desc})
    try:
        req = urllib.request.Request(f"{URL}/api/upload?{q}", data=body, method="POST")
        urllib.request.urlopen(req, timeout=timeout).read()
        print(f"채점 사이트 전송 완료: {URL} ({name})")
        return True
    except Exception as e:  # 서버 꺼짐 등은 평가 자체를 막지 않는다
        print(f"채점 사이트 전송 건너뜀 ({type(e).__name__})")
        return False
