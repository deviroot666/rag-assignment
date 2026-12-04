"""Anthropic 호출 공통 래퍼: Haiku 5.5 고정(rag/CLAUDE.md 규칙), 구조화 출력, 사용량·지연 기록."""
import json
import os
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # rag/.env의 CLAUDE_API_KEY
MODEL = "claude-haiku-5-5"
_client = None


def client():
    global _client
    if _client is None:
        key = os.getenv("CLAUDE_API_KEY")
        if not key:
            raise RuntimeError("rag/.env에서 CLAUDE_API_KEY를 찾을 수 없습니다.")
        _client = Anthropic(api_key=key)
    return _client


# PROMPT_CACHE 실험(G): 미설정=현행(모든 system에 cache_control), 0=전부 끔, 1=최소 캐시 길이(Haiku 5.5는 512토큰)를 넘는 단계만 켬.
# 한국어 약관 프롬프트는 글자 수 ≈ 토큰 수라 600자 이상만 대상으로 본다(측정: 재질의 455토큰만 미달, 나머지 단계 system은 621~1734토큰).
PROMPT_CACHE = os.getenv("PROMPT_CACHE")
MIN_CACHE_CHARS = 600


def system_blocks(text):
    """고정 system은 cache_control로 prefix 캐시 대상에 올린다(PROMPT_CACHE로 끄거나 길이 기준 적용).
    CACHE_SALT 환경변수가 있으면 system 앞에 붙여 이전 실행의 캐시를 쓰지 않는 cold 상태로 측정할 수 있다(eval/cache_check.py)."""
    salt = os.getenv("CACHE_SALT")
    if salt:
        text = f"[측정 {salt}]" + chr(10) + text
    block = {"type": "text", "text": text}
    if PROMPT_CACHE == "0" or (PROMPT_CACHE == "1" and len(text) < MIN_CACHE_CHARS):
        return [block]
    return [{**block, "cache_control": {"type": "ephemeral"}}]


def usage_dict(u):
    return {"in": u.input_tokens, "out": u.output_tokens,
            "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}


def call_json(stage, system, user, schema, trace, max_tokens=1500):
    """구조화 출력(JSON Schema) 호출. 결과 dict를 돌려주고 trace에 단계·지연·토큰을 남긴다."""
    for attempt in range(2):  # 출력이 한도에서 잘리면 한도를 키워 한 번 더 시도
        t = time.time()
        r = client().messages.create(
            model=MODEL, max_tokens=max_tokens, system=system_blocks(system),
            messages=[{"role": "user", "content": user}],
            thinking={"type": "disabled"},  # 사고 과정은 스키마의 condition_checks로 대신해 지연을 줄인다
            output_config={"format": {"type": "json_schema", "schema": schema}})
        trace.append({"stage": stage, "sec": round(time.time() - t, 2), **usage_dict(r.usage)})
        if r.stop_reason != "max_tokens":
            return json.loads(next(b.text for b in r.content if b.type == "text"))
        max_tokens *= 2
    raise RuntimeError(f"{stage}: 출력이 max_tokens에서 잘렸습니다.")


def call_json_stream(stage, system, user, schema, trace, on_text, max_tokens=1500):
    """call_json과 같지만 응답을 스트리밍으로 받는다. JSON의 "answer" 값이 생기는 대로 on_text(새 글자)를 부른다."""
    from stream_json import AnswerStreamer
    streamer = AnswerStreamer()
    t = time.time()
    with client().messages.stream(
            model=MODEL, max_tokens=max_tokens, system=system_blocks(system),
            messages=[{"role": "user", "content": user}], thinking={"type": "disabled"},
            output_config={"format": {"type": "json_schema", "schema": schema}}) as s:
        for delta in s.text_stream:
            out = streamer.feed(delta)
            if out:
                on_text(out)
        r = s.get_final_message()
    trace.append({"stage": stage, "sec": round(time.time() - t, 2), **usage_dict(r.usage)})
    if r.stop_reason == "max_tokens":  # 잘렸으면 한도를 키워 스트리밍 없이 다시 받는다
        return call_json(stage, system, user, schema, trace, max_tokens=max_tokens * 2)
    return json.loads(next(b.text for b in r.content if b.type == "text"))
