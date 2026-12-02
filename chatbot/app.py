"""FastAPI 백엔드: 고객 선택, 세션 상태, 턴 처리(진행 상황 SSE). API 키·모델 호출·도구 실행은 전부 서버에서 한다."""
import json
import queue
import secrets
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import pipeline
import retriever
import tools

BASE = Path(__file__).resolve().parent
app = FastAPI(title="보험 상담사용 약관 챗봇")
SESSIONS = {}  # sid -> {"customer_id", "state", "memory", "history", "lock"}
LOG_DIR = BASE / "data" / "logs"


@app.on_event("startup")
def _warm():
    threading.Thread(target=retriever.warmup, daemon=True).start()  # 첫 질문 지연을 줄이려고 모델 미리 로드


class StartIn(BaseModel):
    customer_id: str = ""


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


def get_session(request: Request):
    s = SESSIONS.get(request.cookies.get("sid", ""))
    if not s:
        raise HTTPException(401, "대화를 먼저 시작하세요.")
    return s


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "chat.html")


@app.get("/api/customers")
def customers():
    return {cid: {"customer": c["customer"], "riders": c["riders"], "contract_date": c["contract_date"]}
            for cid, c in tools.CONTRACTS.items()}


@app.post("/api/start")
def start(body: StartIn):
    """새 대화 시작(고객 선택, 상태·메모리 초기화)."""
    if body.customer_id and body.customer_id not in tools.CONTRACTS:
        raise HTTPException(400, "없는 고객입니다.")
    sid = secrets.token_urlsafe(16)
    SESSIONS[sid] = {"customer_id": body.customer_id, "state": pipeline.new_session_state(),
                     "memory": [], "history": [], "lock": threading.Lock()}
    resp = JSONResponse({"ok": True, "state": SESSIONS[sid]["state"]})
    resp.set_cookie("sid", sid, httponly=True, samesite="lax")
    return resp


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    session = get_session(request)
    q = queue.Queue()

    def work():
        with session["lock"]:
            try:
                result = pipeline.run_turn(session, body.message.strip(), session["customer_id"],
                                           emit=lambda t: q.put(("stage", t)),
                                           on_token=lambda t: q.put(("token", t)))
                session["history"].append(result)
                _log(session, result)
                q.put(("result", result))
            except Exception as e:  # 모델·검색 오류는 화면에 알린다
                q.put(("error", f"{type(e).__name__}: {e}"))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while True:
            item = q.get()
            if item is None:
                return
            yield f"event: {item[0]}\ndata: {json.dumps(item[1], ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def _log(session, result):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in result.items() if k != "evidence"}
    with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"customer_id": session["customer_id"], **slim}, ensure_ascii=False) + "\n")
