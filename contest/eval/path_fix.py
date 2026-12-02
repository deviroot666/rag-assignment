"""위계 위치(특약 > 관 > 조) 고치기. 기존 eval/chunks_meta.json은 그대로 두고 eval/chunks_meta_v2.json을 만든다. policy.pdf 구조만 쓴다(질문은 보지 않음).
기존 방식의 문제: (1) 청크가 시작하는 지점의 마지막 조 이름을 붙여서, 앞 조의 끝자락으로 시작하는 청크는 내용이 대부분 다음 조여도 앞 조 이름이 붙는다.
 (2) 부표·별첨 표·목차 같은 경계가 없어 조 이름이 뒤쪽 부표·표·다음 특약 목차까지 이어진다.
고친 방식:
 - 경계 줄: 부표(`부표1｜ 제목`, `[부표1] 제목`), 별첨(`[별첨2] 표 3. 장해분류표`, `[별첨1] 제목`), 목차(`약 관 목 차`, `목 차`).
   경계가 나오면 관·조를 지우고 조 자리에 경계 제목을 붙인다. 목차 안의 관·조 줄은 무시하고, 특약 제목 줄 바로 뒤에 제1관(또는 제1조)이 나오면 목차가 끝난다.
 - 조의 범위는 다음 조·관·경계가 나오면 끝난다. 청크에는 그 청크 글자를 가장 많이 덮는 (관, 조)를 붙인다.
사용: python -m eval.path_fix   → 점검 숫자와 예시 출력, chunks_meta_v2.json 저장
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_chunker import NOISE_RE, _heading  # noqa: E402
from eval.path_index import GWAN_RE, _section  # noqa: E402
from eval.windows import _doc  # noqa: E402

LEAD = re.compile(r"^[#\*\s]+")
BUPYO = re.compile(r"^\[?\s*(부표\s*\d+)\s*[\]｜|]\s*(\S.{0,40}?)\s*$")
BYULCHEOM = re.compile(r"^\[(별첨\s*\d+)\]\s*(\S.{0,50}?)(?:\s+\d{1,3})?\s*$")
TOC = re.compile(r"^(약\s*관\s*)?목\s*차$")
TITLE = re.compile(r"\((무배당|유배당)[^)]*\)\s*$")


def events(doc):
    """[(위치, 종류, 값)] 종류: gwan, jo, bound(경계 제목), toc, title"""
    ev, pos = [], 0
    for ln in doc.split("\n"):
        s = LEAD.sub("", ln.strip()).strip()
        if s and not NOISE_RE.match(s) and not s.startswith("|"):
            m = GWAN_RE.match(ln.strip())
            if TOC.match(s):
                ev.append((pos, "toc", "약관 목차"))
            elif BYULCHEOM.match(s) and len(s) < 70:
                b = BYULCHEOM.match(s)
                ev.append((pos, "bound", re.sub(r"\s+", "", b.group(1)) + " " + b.group(2).strip()))
            elif BUPYO.match(s) and not s.endswith(("다.", "다")):
                b = BUPYO.match(s)
                ev.append((pos, "bound", re.sub(r"\s+", "", b.group(1)) + " " + b.group(2).strip()))
            elif TITLE.search(s) and len(s) < 60:
                ev.append((pos, "title", s))
            elif m and len(re.findall(r"제\s*\d+\s*관", s)) == 1:
                ev.append((pos, "gwan", re.sub(r"\s+", "", m.group(1)) + " " + m.group(2).strip()))
            else:
                h = _heading(ln)
                if h:
                    ev.append((pos, "jo", h))
        pos += len(ln) + 1
    return ev


LAST = {}


def build():
    from eval.build_v2 import CHUNKS
    st = _doc()
    doc, spans = st["doc"], st["spans"]
    ev = events(doc)
    # 구획(특약)이 바뀌는 위치: 그 구획 첫 청크의 시작
    sec_of = [_section(c["page"])["name"] for c in CHUNKS]
    resets = [(spans[i][0], "reset", sec_of[i]) for i in range(len(CHUNKS)) if i == 0 or sec_of[i] != sec_of[i - 1]]
    tl, state, toc, first, top = [], ("", "", ""), False, None, None  # 상태 = (관 또는 경계 제목, 조, 종류)
    allev = sorted(ev + resets, key=lambda x: (x[0], x[1] != "reset"))
    for pos, kind, val in allev:
        if kind == "bound":
            val = re.split(r"\s*\[(?:부표|별첨)", val.replace("*", "").strip())[0].strip()
        if kind == "reset":
            state, toc, top, front = ("", "", ""), False, None, val.startswith("앞부분")
        elif kind == "toc":
            state, toc, first, top = ("", val, "목차"), True, None, None
        elif kind == "title":
            if toc and front:  # 앞부분의 전체 목차는 다음 문서(가이드북·요약서) 제목에서 끝난다
                state, toc = ("", "", ""), False
        elif toc:
            # 목차 안의 관·조·부표 줄은 무시한다. 목차의 첫 제목이 다시 나오면(본문 시작) 또는 별첨 쪽 머리글이 나오면 목차가 끝난다.
            if kind in ("gwan", "jo"):
                if first is None:
                    first = val
                elif val == first:
                    toc = False
            elif kind == "bound" and val.startswith("별첨"):
                toc = False
        if not toc and kind in ("gwan", "jo", "bound"):
            if kind == "bound":
                if val != top:
                    # 별첨1(법 조문 인용)은 조문 제목이 따로 있으므로 제목을 붙이지 않고 앞의 조 이름만 끊는다
                    top, state = val, (("", "", "") if val.startswith("별첨1") else (val, "", "경계"))
            elif kind == "gwan":
                top, state = None, (val, "", "")
            else:
                state = (state[0], val, "경계" if state[0] == top and top else "")
        tl.append((pos, state))
    LAST["tl"] = tl
    meta = []
    for i, (c, (s, e)) in enumerate(zip(CHUNKS, spans)):
        cov, cur, last = Counter(), ("", "", ""), s
        for pos, stt in tl:
            if pos <= s:
                cur = stt
            elif pos < e:
                cov[cur] += pos - last
                cur, last = stt, pos
            else:
                break
        cov[cur] += e - last
        gwan, jo, kind = max(cov.items(), key=lambda x: x[1])[0]
        sec = _section(c["page"])
        meta.append({"id": c["id"], "page": c["page"], "section": sec["name"], "kind": sec["kind"], "gwan": gwan, "jo": jo, "why": kind,
                     "depth": 1 + bool(gwan) + bool(jo), "tags": ["#" + re.sub(r"\s+", "", sec["name"])] + ["#" + re.sub(r"\s+", "_", x) for x in (gwan, jo) if x]})
    return meta, ev


def main():
    from eval.path_index import _prefix
    old = json.loads((HERE / "chunks_meta.json").read_text(encoding="utf-8"))
    new, ev = build()
    (HERE / "chunks_meta_v2.json").write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    ch = [i for i, (a, b) in enumerate(zip(old, new)) if (a["gwan"], a["jo"]) != (b["gwan"], b["jo"])]
    kinds = Counter(k for _, k, _ in ev)
    why = Counter("부표·별첨 표 경계 뒤" if new[i]["why"] == "경계" else "목차" if new[i]["why"] == "목차" else "관·구역이 바뀐 뒤 조 제목 전(조 없음)" if not new[i]["jo"] else "조 범위 기준(가장 많이 덮는 조)" for i in ch)
    print(f"경계 줄: 부표·별첨 {kinds['bound']}개, 목차 {kinds['toc']}개, 특약·상품 제목 줄 {kinds['title']}개, 관 {kinds['gwan']}개, 조 {kinds['jo']}개")
    print(f"위계 위치가 바뀐 청크 {len(ch)}/{len(old)}개: " + ", ".join(f"{k} {v}" for k, v in why.most_common()))
    sec = Counter(new[i]["kind"] for i in ch)
    print("  구획 종류별: " + ", ".join(f"{k} {v}" for k, v in sec.most_common()))
    from eval.build_v2 import CHUNKS
    seen = Counter()
    for i in ch:
        k = new[i]["why"] or ("조없음" if not new[i]["jo"] else "조범위")
        if seen[k] >= 2 or sum(seen.values()) >= 8:
            continue
        seen[k] += 1
        print(f"  예시 {CHUNKS[i]['id']} ({old[i]['page']}쪽): {_prefix(old[i], 'path').strip()} → {_prefix(new[i], 'path').strip()} | 본문: {CHUNKS[i]['text'][:60]!r}")
    (HERE / "path_fix_changed.json").write_text(json.dumps(ch), encoding="utf-8")


if __name__ == "__main__":
    main()
