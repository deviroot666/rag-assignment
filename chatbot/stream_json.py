"""스트리밍 JSON에서 "answer" 문자열 값만 골라내는 증분 파서.

모델은 구조화 출력(JSON)을 조각(delta)으로 흘려보낸다. 조각을 이어 붙이다가 "answer": " 뒤부터는
이스케이프(\\n, \\", \\uXXXX)를 풀어 화면에 바로 보낼 글자만 돌려준다. 값이 끝나는 따옴표를 만나면 멈춘다.
"""
import re

_START = re.compile(r'"answer"\s*:\s*"')
_ESC = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", '"': '"', "\\": "\\"}


class AnswerStreamer:
    def __init__(self):
        self.buf = ""
        self.i = None      # 다음에 읽을 위치 (answer 값 시작 전에는 None)
        self.done = False

    def feed(self, delta):
        """새 조각을 넣고, 이번에 새로 확정된 answer 글자를 돌려준다."""
        if self.done:
            return ""
        self.buf += delta
        if self.i is None:
            m = _START.search(self.buf)
            if not m:
                return ""
            self.i = m.end()
        out = []
        buf, i = self.buf, self.i
        while i < len(buf):
            c = buf[i]
            if c == '"':
                self.done = True
                i += 1
                break
            if c == "\\":
                if i + 1 >= len(buf):
                    break                      # 이스케이프가 조각 경계에서 잘림: 다음 조각을 기다린다
                n = buf[i + 1]
                if n == "u":
                    if i + 6 > len(buf):
                        break
                    try:
                        out.append(chr(int(buf[i + 2:i + 6], 16)))
                    except ValueError:
                        out.append("?")
                    i += 6
                    continue
                out.append(_ESC.get(n, n))
                i += 2
                continue
            out.append(c)
            i += 1
        self.i = i
        return "".join(out)
