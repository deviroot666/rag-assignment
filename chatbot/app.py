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
SUMMARY_DIR = BASE / "data" / "summaries"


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
def start(body: StartIn, request: Request):
    """새 대화 시작(고객 선택, 상태·메모리 초기화). 이전 상담이 있으면 요약을 뒤에서 저장한다."""
    old = SESSIONS.pop(request.cookies.get("sid", ""), None)
    if old:
        threading.Thread(target=_summarize_on_end, args=(old,), daemon=True).start()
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


@app.post("/api/summary")
def summary(request: Request):
    """지금까지의 상담을 요약한다(상담 기록·인수인계용)."""
    session = get_session(request)
    with session["lock"]:
        out = pipeline.summarize(session["history"], session["customer_id"])
        if out is not None:
            out["saved"] = pipeline.save_summary(out, session["customer_id"], SUMMARY_DIR).name
            session["summarized_turns"] = len(session["history"])
    if out is None:
        raise HTTPException(400, "요약할 상담 내용이 없습니다.")
    return out


def _summarize_on_end(old):
    """상담 종료(새 대화 시작) 시, 아직 요약하지 않은 이전 상담이 있으면 요약해 저장한다(화면 대기 없이 뒤에서)."""
    with old["lock"]:
        if not old["history"] or old.get("summarized_turns") == len(old["history"]):
            return
        try:
            out = pipeline.summarize(old["history"], old["customer_id"])
            if out:
                pipeline.save_summary(out, old["customer_id"], SUMMARY_DIR)
        except Exception:
            pass


class ScriptIn(BaseModel):
    turn: int | None = None


@app.post("/api/script")
def script(body: ScriptIn, request: Request):
    """고객에게 읽어 줄 안내 멘트(기본: 가장 최근 답변 턴)."""
    session = get_session(request)
    with session["lock"]:
        out = pipeline.customer_script(session["history"], session["customer_id"], body.turn)
    if out is None:
        raise HTTPException(400, "안내 멘트를 만들 답변이 없습니다.")
    return out


def _log(session, result):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in result.items() if k != "evidence"}
    with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"customer_id": session["customer_id"], **slim}, ensure_ascii=False) + "\n")
