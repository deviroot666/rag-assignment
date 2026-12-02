"""강의 체크리스트 두 가지(GPU 불필요). 기준 = run99(원문 그대로 500자 본문, 2026-12-02 본문 기준 변경). 순위는 run99 그대로.
  T  표 규칙 T1: 1위와 2위가 둘 다 부표·별첨 표 청크일 때만, 질문의 글자 2-gram을 더 많이 담은 쪽을 1위로.
  A  목차·간지·글자가 거의 없는 청크를 5칸 후보에서 빼고 다음 후보를 올린다.
  B  조항 맞춤 창: 청크가 속한 조항(새 위계 위치 기준)이 공백·문장부호를 뺀 500자 안에 들어가면 조항 시작부터 통째로 담고 남는 자리는 뒤 본문으로 채운다.
     안 들어가면 지금 방식(청크 가운데, 앞뒤 균등). 창을 바꾼 뒤 중복 교체(70%)를 다시 적용한다.
사용: python -m eval.v3_ab a [--run run115] | python -m eval.v3_ab b [--run run116]"""
import argparse
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
import eval.build_v2 as B
from eval import path_fix
from eval.evaluate import load_clause_ranges, passage_ok
from eval.fill import clean_ext
from eval.judge import bigrams, normalize
from eval.fill import clean_text
from eval.v3_len import fill_max
from eval.v3_pathfix import np_body, prep
from eval.v3_r75 import fill_piece, t_np
from eval.windows import _doc

META2, _ = path_fix.build()
TL = path_fix.LAST["tl"]
ST = _doc()
ranges = load_clause_ranges()
rank = lambda it, t5: next((i + 1 for i, p in enumerate(t5) if passage_ok(it, p, ranges)), None)  # noqa: E731
NP = {}


def own_np(ci):
    if ci not in NP:
        NP[ci] = clean_text(clean_ext(B.CHUNKS[ci]["text"][:500])).strip()  # 원문 그대로 기준
    return NP[ci]


def junk_set():
    page_chars = {}
    for c in B.CHUNKS:
        page_chars[c["page"]] = page_chars.get(c["page"], 0) + len(normalize(clean_ext(c["text"])))
    toc = {i for i, m in enumerate(META2) if m["why"] == "목차"}
    thin_page = {i for i, c in enumerate(B.CHUNKS) if page_chars[c["page"]] < 200}
    tiny = {i for i, c in enumerate(B.CHUNKS) if len(normalize(clean_ext(c["text"]))) < 40}
    return toc, thin_page - toc, tiny - toc - thin_page


def cov(a_text, b_text):
    a, b = bigrams(a_text), bigrams(b_text)
    t = sum(a.values())
    return sum(min(n, b[k]) for k, n in a.items()) / t if t else 0.0


def five_np(order, rows, body_fn, skip=frozenset()):
    """run106과 같은 규칙(중복 교체 70%, 5위 임베딩 1위)을 주어진 본문 함수로 다시 적용. [(본문 dict, ci)]"""
    kept, dropped = [], []
    for p in order:
        if p["ci"] in skip:
            continue
        if kept and any(cov(own_np(p["ci"]), k[0]["text"]) >= 0.7 - 1e-12 for k in kept):
            dropped.append(p)
            continue
        kept.append(({"text": body_fn(p["ci"]), "page": p["page"]}, p["ci"]))
        if len(kept) == 5:
            break
    kept += [({"text": body_fn(p["ci"]), "page": p["page"]}, p["ci"]) for p in dropped[:5 - len(kept)]]
    e1 = min((p for p in rows if p["ci"] not in skip), key=lambda p: p["emb"])
    if not any(cov(own_np(e1["ci"]), k[0]["text"]) >= 0.7 - 1e-12 for k in kept):
        kept = kept[:4] + [({"text": body_fn(e1["ci"]), "page": e1["page"]}, e1["ci"])]
    return kept


_fp = {}


def body_std(ci):
    if ci not in _fp:
        _fp[ci] = fill_max({"ci": ci})  # run99 방식: 원문 그대로 500자
    return _fp[ci]


def jo_span(ci):
    """청크가 속한 조항의 문서 구간(없거나 조가 아니면 None)."""
    m = META2[ci]
    if not m["jo"] or m["why"]:
        return None
    s, e = ST["spans"][ci]
    best, seg = 0, None
    i = 0
    while i < len(TL):
        j = i
        while j + 1 < len(TL) and TL[j + 1][1] == TL[i][1]:
            j += 1
        a, b = TL[i][0], (TL[j + 1][0] if j + 1 < len(TL) else len(ST["doc"]))
        if TL[i][1][:2] == (m["gwan"], m["jo"]):
            ov = max(0, min(e, b) - max(s, a))
            if ov > best:
                best, seg = ov, (a, b)
        i = j + 1
    return seg


_fj, FIT = {}, {}


def body_jo(ci):
    if ci not in _fj:
        seg = jo_span(ci)
        txt = None
        if seg:
            jo = clean_text(clean_ext(ST["doc"][seg[0]:seg[1]])).strip()
            if 0 < len(jo) <= 500:  # 조항이 원문 500자 안에 들어가면 조항 시작부터 통째로, 남는 자리는 뒤 본문
                txt = clean_text(jo + " " + clean_ext(ST["doc"][seg[1]:seg[1] + 3000])).strip()[:500].rstrip()
        FIT[ci] = txt is not None
        _fj[ci] = txt or body_std(ci)
    return _fj[ci]


def base_rows(split):
    out = []
    for key, q, it, rows, top, bsc in prep(split, False):
        order = B.arrange_c(q, top, bsc)
        from eval.v3_pathfix import five
        bod = [np_body(t) for t in five(q, rows, order, None)]
        out.append(dict(key=key, q=q, it=it, rows=rows, order=order, b5=[b for b, _ in bod], src=[c for _, c in bod]))
    return out


def report(name, S, newS, C, newC, extra=""):
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    new = {r["key"]: rank(r["it"], [b for b, _ in n]) for r, n in zip(S, newS)}
    n = len(old)
    m = lambda d: (sum(v == 1 for v in d.values()) / n, sum(v is not None for v in d.values()) / n, sum(1 / v if v else 0 for v in d.values()) / n)  # noqa: E731
    fix = sum(new[k] == 1 and old[k] != 1 for k in old)
    brk = sum(old[k] == 1 and new[k] != 1 for k in old)
    print(f"{name} synth: Hit@1 {m(old)[0]:.3f} → {m(new)[0]:.3f} / Hit@5 {m(old)[1]:.3f} → {m(new)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → {m(new)[2]:.4f} | 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d}"
          f" | 순위 오름 {sum((new[k] or 9) < (old[k] or 9) for k in old)} / 내림 {sum((new[k] or 9) > (old[k] or 9) for k in old)} | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in old if old[k] != new[k]) or "없음") + extra)
    d1 = sum(r["b5"][0]["text"] != n[0][0]["text"] for r, n in zip(C, newC))
    d5 = sum([b["text"] for b in r["b5"]] != [b["text"] for b, _ in n] for r, n in zip(C, newC))
    print(f"{name} 대회 질문 250개: run99와 1위가 달라진 문항 {d1}, 5칸이 달라진 문항 {d5}")
    return fix, brk, old, new


def save(run, C, newC, note):
    from eval.make_run01 import check_format
    out = [{"id": r["key"], "question": r["q"], "contexts": [b["text"][:500] for b, _ in n]} for r, n in zip(C, newC)]
    d = CONTEST / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"submission_{run}.json"
    assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
    path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    errs, size = check_format(path)
    print(f"{run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB)")
    (d / "config.json").write_text(json.dumps({"run": run, "기준": "run99", "본문": "원문 그대로 500자", "변경": note, "명령": "python -m eval.v3_ab " + " ".join(sys.argv[1:]), "seed": 42, "API": "사용 안 함"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not errs:
        (CONTEST / "runs" / "_send" / path.name).write_bytes(path.read_bytes())


def cmd_a(run):
    toc, thin, tiny = junk_set()
    junk = toc | thin | tiny
    print(f"A. 뺄 청크 {len(junk)}/772개: 목차 {len(toc)}, 글자가 거의 없는 쪽(간지 등, 쪽 전체 200자 미만)의 청크 {len(thin)}, 그 밖에 40자 미만 청크 {len(tiny)} — 모두 nano 전체 재순위 후보에 들어 있다")
    S, C = base_rows("synth"), base_rows("contest")
    cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
    for nm, R in (("대회 250문항", C), ("synth 242문항", S)):
        print(f"  {nm}: 그런 청크가 1위인 문항 {sum(r['src'][0] in junk for r in R)}, 5칸 중 하나라도 있는 문항 {sum(any(c in junk for c in r['src']) for r in R)} (목차만: 1위 {sum(r['src'][0] in toc for r in R)}, 5칸 {sum(any(c in toc for c in r['src']) for r in R)})")
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    print(f"  synth: 그런 청크가 1위이고 정답이 2~5위에 있는 문항 {sum(r['src'][0] in junk and (old[r['key']] or 0) >= 2 for r in S)}"
          f" | 정답 출처가 그런 청크인 synth 문항 {sum(cid.get(r['it']['source_chunk']) in junk for r in S)} (목차 {sum(cid.get(r['it']['source_chunk']) in toc for r in S)})")
    newS = [five_np(r["order"], r["rows"], body_std, junk) for r in S]
    newC = [five_np(r["order"], r["rows"], body_std, junk) for r in C]
    # 빼지 않은 문항은 run106 본문 그대로 둔다(다시 만든 5칸이 run106과 같은지도 확인)
    same = sum([b["text"] for b in r["b5"]] == [b["text"] for b, _ in five_np(r["order"], r["rows"], body_std)] for r in C)
    newS = [n if any(c in junk for c in r["src"]) else list(zip(r["b5"], r["src"])) for r, n in zip(S, newS)]
    newC = [n if any(c in junk for c in r["src"]) else list(zip(r["b5"], r["src"])) for r, n in zip(C, newC)]
    print(f"  (검증: 같은 규칙으로 다시 만든 5칸이 run99와 같은 문항 {same}/250)")
    fix, brk, o, n_ = report("A", S, newS, C, newC)
    src_junk = [r["key"] for r in S if cid.get(r["it"]["source_chunk"]) in junk]
    print(f"  정답 출처가 뺀 청크인 synth 문항 {len(src_junk)}개의 순위 변화: " + (", ".join(f"{k} {o[k]}→{n_[k]}" for k in src_junk) or "없음"))
    if run and fix > brk:
        save(run, C, newC, "목차·간지·글자가 거의 없는 청크를 5칸 후보에서 빼고 다음 후보를 올림")
    elif run:
        print("  synth에서 고침이 깸보다 많지 않아 파일을 만들지 않았다.")


def cmd_b(run):
    S, C = base_rows("synth"), base_rows("contest")
    key2 = lambda ci: (META2[ci]["section"], META2[ci]["gwan"], META2[ci]["jo"]) if ci is not None else None  # noqa: E731
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    low = [r for r in S if (old[r["key"]] or 0) >= 2]
    same_s = sum(key2(r["src"][old[r["key"]] - 1]) == key2(r["src"][0]) and META2[r["src"][0]]["jo"] != "" for r in low)
    same_c = sum(key2(r["src"][0]) == key2(r["src"][1]) and r["src"][0] is not None and META2[r["src"][0]]["jo"] != "" for r in C)
    print(f"B. synth에서 정답이 2~5위인 {len(low)}문항 중 정답 passage가 1위 passage와 같은 조항인 문항 {same_s} | 대회 질문에서 1위와 2위가 같은 조항인 문항 {same_c}/250")
    newS = [five_np(r["order"], r["rows"], body_jo) for r in S]
    newC = [five_np(r["order"], r["rows"], body_jo) for r in C]
    used = [ci for n in newC for _, ci in n]
    print(f"  대회 5칸 1,250개 중 조항이 500자 안에 들어가 조항 맞춤 창을 쓴 passage {sum(FIT.get(ci, False) for ci in used)}개")
    fix, brk, _, _ = report("B", S, newS, C, newC)
    # 창만 바꾼 효과 분리: 중복 교체를 같은 방식으로 다시 적용한 '지금 창' 구성과 비교
    stdS = [five_np(r["order"], r["rows"], body_std) for r in S]
    o2 = {r["key"]: rank(r["it"], [b for b, _ in n]) for r, n in zip(S, stdS)}
    n2 = {r["key"]: rank(r["it"], [b for b, _ in n]) for r, n in zip(S, newS)}
    print(f"  (창만 바꾼 효과: 같은 중복 교체 구현에서 지금 창 → 조항 맞춤 창) 고침 {sum(n2[k] == 1 and o2[k] != 1 for k in o2)} / 깸 {sum(o2[k] == 1 and n2[k] != 1 for k in o2)}"
          f" | Hit@1 {sum(v == 1 for v in o2.values()) / len(o2):.3f} → {sum(v == 1 for v in n2.values()) / len(n2):.3f} | 바뀐 문항: " + (", ".join(f"{k} {o2[k]}→{n2[k]}" for k in o2 if o2[k] != n2[k]) or "없음"))
    # 1위 passage만 조항 맞춤 창으로 바꾸고 2~5위는 run106 그대로 둔 경우
    one = {}
    for r in S:
        b5 = list(r["b5"])
        if r["src"][0] is not None:
            b5[0] = {"text": body_jo(r["src"][0]), "page": b5[0]["page"]}
        one[r["key"]] = rank(r["it"], b5)
    o1 = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    print(f"  (5칸 구성은 run106 그대로, 본문 창만 전부 조항 맞춤으로) 1위 창만 바꿈: 고침 {sum(one[k] == 1 and o1[k] != 1 for k in o1)} / 깸 {sum(o1[k] == 1 and one[k] != 1 for k in o1)}")
    allw = {r["key"]: rank(r["it"], [({"text": body_jo(c), "page": b["page"]} if c is not None else b) for b, c in zip(r["b5"], r["src"])]) for r in S}
    print(f"  5칸 모두 창만 바꿈(구성·중복 교체는 run106 그대로): 고침 {sum(allw[k] == 1 and o1[k] != 1 for k in o1)} / 깸 {sum(o1[k] == 1 and allw[k] != 1 for k in o1)} | 순위 오름 {sum((allw[k] or 9) < (o1[k] or 9) for k in o1)} / 내림 {sum((allw[k] or 9) > (o1[k] or 9) for k in o1)}"
          + " | 바뀐 문항: " + (", ".join(f"{k} {o1[k]}→{allw[k]}" for k in o1 if o1[k] != allw[k]) or "없음"))
    if run and fix > brk:
        save(run, C, newC, "조항 맞춤 창(조항이 500자 안에 들어가면 조항 시작부터 통째로) + 중복 교체 재적용")
    elif run:
        print("  synth에서 고침이 깸보다 많지 않아 파일을 만들지 않았다.")


def cmd_a2(run):
    """A 재평가: 목차 청크 32개만 후보에서 뺀다. synth는 정답 출처가 목차 청크인 문항을 뺀 기준과 전체 기준을 함께 낸다."""
    toc, _, _ = junk_set()
    S, C = base_rows("synth"), base_rows("contest")
    cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
    mk = lambda R: [five_np(r["order"], r["rows"], body_std, toc) if any(c in toc for c in r["src"]) else list(zip(r["b5"], r["src"])) for r in R]  # noqa: E731
    newS, newC = mk(S), mk(C)
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    new = {r["key"]: rank(r["it"], [b for b, _ in n]) for r, n in zip(S, newS)}
    tsrc = {r["key"] for r in S if cid.get(r["it"]["source_chunk"]) in toc}

    def line(keys, nm):
        n = len(keys)
        m = lambda d: (sum(d[k] == 1 for k in keys) / n, sum(d[k] is not None for k in keys) / n, sum(1 / d[k] if d[k] else 0 for k in keys) / n)  # noqa: E731
        fix = sum(new[k] == 1 and old[k] != 1 for k in keys)
        brk = sum(old[k] == 1 and new[k] != 1 for k in keys)
        print(f"  {nm} ({n}문항): 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {m(old)[0]:.3f} → {m(new)[0]:.3f} / Hit@5 {m(old)[1]:.3f} → {m(new)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → {m(new)[2]:.4f}"
              f" | 순위 오름 {sum((new[k] or 9) < (old[k] or 9) for k in keys)} / 내림 {sum((new[k] or 9) > (old[k] or 9) for k in keys)} | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in keys if old[k] != new[k]) or "없음"))
        return fix, brk
    print(f"A2. 목차 청크 {len(toc)}개만 뺌 | synth에서 5칸에 목차 청크가 있는 문항 {sum(any(c in toc for c in r['src']) for r in S)}, 대회 {sum(any(c in toc for c in r['src']) for r in C)}")
    fix, brk = line([k for k in old if k not in tsrc], "정답 출처가 목차인 문항을 뺀 기준")
    line(list(old), "전체 기준")
    ch = [(r, n) for r, n in zip(C, newC) if r["src"][0] != n[0][1]]
    print(f"  대회 질문 250개: 1위가 달라지는 문항 {len(ch)} (" + ", ".join(f"{r['key']}: 새 1위가 기존 {'2위' if n[0][1] == r['src'][1] else str(r['src'].index(n[0][1]) + 1) + '위' if n[0][1] in r['src'] else '5칸 밖 후보'}" for r, n in ch)
          + f") | 5칸이 달라지는 문항 {sum([c for _, c in n] != r['src'] for r, n in zip(C, newC))}")
    if run and brk == 0:
        save(run, C, newC, "목차 청크 32개를 5칸 후보에서 빼고 다음 후보를 올림(본문은 원문 그대로 500자)")
    elif run:
        print("  목차 출처 문항을 뺀 기준으로 깸이 있어 파일을 만들지 않았다.")


def area(ci):
    """본문 밖 청크의 구획 이름(본문이면 None). 본문 밖 = 보통약관 제1관 전의 모든 쪽(1~31쪽)과 각 특약·별첨의 목차 쪽 청크. 별첨·부표는 본문."""
    m, pg = META2[ci], int(B.CHUNKS[ci]["page"])
    if m["kind"] == "front":
        return "표지·고객 안내(1~6쪽)" if pg < 7 else "전체 목차(7~10쪽)" if pg < 11 else "약관 가이드북(11~14쪽)" if pg < 15 else "약관 요약서(15~26쪽)" if pg < 27 else "주요보험용어 해설(27~28쪽)" if pg < 29 else "가입부터 지급까지(29~31쪽)"
    # 특약의 목차 쪽만(별첨 232~233쪽의 인용 법령 목록은 본문으로 남긴다). 194쪽은 PDF 글자 사이에 제어문자가 있어 목차 줄 인식에서 빠졌으므로 글자로 직접 확인한다.
    if m["kind"] == "special" and (m["why"] == "목차" or __import__("re").search(r"약.?관.?목.?차", B.CHUNKS[ci]["text"][:40]) is not None):
        return "특약 목차"
    return None


def cmd_a3(run):
    from collections import Counter
    out = {i: area(i) for i in range(len(B.CHUNKS)) if area(i)}
    skip = set(out)
    cnt = Counter(out.values())
    pages = sorted({int(B.CHUNKS[i]["page"]) for i in skip if out[i] == "특약 목차"})
    print(f"A3. 본문 밖 청크 {len(skip)}/772개: " + ", ".join(f"{k} {v}" for k, v in cnt.items()) + f" | 특약 목차 쪽: {pages}")
    S, C = base_rows("synth"), base_rows("contest")
    cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
    mk = lambda R: [five_np(r["order"], r["rows"], body_std, skip) if any(c in skip for c in r["src"]) else list(zip(r["b5"], r["src"])) for r in R]  # noqa: E731
    newS, newC = mk(S), mk(C)
    for nm, R, N in (("대회 250문항", C, newC), ("synth 242문항", S, newS)):
        first = [(r, n) for r, n in zip(R, N) if r["src"][0] in skip]
        print(f"  {nm}: 본문 밖 청크가 1위인 문항 {len(first)}, 2~5위에 있는 문항 {sum(any(c in skip for c in r['src'][1:]) for r in R)}")
        for r, n in first:
            pos = (str(r["src"].index(n[0][1]) + 1) + "위") if n[0][1] in r["src"] else "5칸 밖 후보"
            extra = ""
            if r["it"] is not None:
                extra = f" | 정답 출처: {'본문 밖' if cid.get(r['it']['source_chunk']) in skip else '본문'}, 정답 순위 {rank(r['it'], r['b5'])} → {rank(r['it'], [b for b, _ in n])}"
            print(f"    {r['key']}: 1위가 {out[r['src'][0]]} ({B.CHUNKS[r['src'][0]]['page']}쪽) → 빼면 새 1위는 기존 {pos}{extra}")
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    new = {r["key"]: rank(r["it"], [b for b, _ in n]) for r, n in zip(S, newS)}
    osrc = {r["key"] for r in S if cid.get(r["it"]["source_chunk"]) in skip}

    def line(keys, nm):
        n = len(keys)
        m = lambda d: (sum(d[k] == 1 for k in keys) / n, sum(d[k] is not None for k in keys) / n, sum(1 / d[k] if d[k] else 0 for k in keys) / n)  # noqa: E731
        fix = sum(new[k] == 1 and old[k] != 1 for k in keys)
        brk = sum(old[k] == 1 and new[k] != 1 for k in keys)
        print(f"  {nm} ({n}문항): 고침 {fix} / 깸 {brk} / 순증 {fix - brk:+d} | Hit@1 {m(old)[0]:.3f} → {m(new)[0]:.3f} / Hit@5 {m(old)[1]:.3f} → {m(new)[1]:.3f} / MRR@5 {m(old)[2]:.4f} → {m(new)[2]:.4f}"
              f" | 순위 오름 {sum((new[k] or 9) < (old[k] or 9) for k in keys)} / 내림 {sum((new[k] or 9) > (old[k] or 9) for k in keys)} | 바뀐 문항: " + (", ".join(f"{k} {old[k]}→{new[k]}" for k in keys if old[k] != new[k]) or "없음"))
        return brk
    brk = line([k for k in old if k not in osrc], f"정답 출처가 본문 밖인 synth {len(osrc)}문항을 뺀 기준")
    line(list(old), "전체 기준")
    print(f"  대회 질문 250개: run99와 1위가 달라지는 문항 {sum(r['src'][0] != n[0][1] for r, n in zip(C, newC))}, 5칸이 달라지는 문항 {sum([c for _, c in n] != r['src'] for r, n in zip(C, newC))}")
    if run and brk == 0:
        save(run, C, newC, "본문 밖 청크(보통약관 제1관 전의 1~31쪽, 특약·별첨 목차 쪽)를 5칸 후보에서 빼고 다음 후보를 올림(본문은 원문 그대로 500자)")
    elif run:
        print("  정답 출처가 본문 밖인 문항을 뺀 기준으로 깸이 있어 파일을 만들지 않았다.")


def cmd_t(run):
    from eval.judge import coverage
    S, C = base_rows("synth"), base_rows("contest")
    cid = {c["id"]: i for i, c in enumerate(B.CHUNKS)}
    table = {i for i, m in enumerate(META2) if m["why"] == "경계"}
    tab = lambda ci: (META2[ci]["section"], META2[ci]["gwan"]) if ci in table else None  # noqa: E731
    old = {r["key"]: rank(r["it"], r["b5"]) for r in S}
    g = [r for r in S if cid.get(r["it"]["source_chunk"]) in table]
    wrong = [r for r in g if old[r["key"]] != 1]
    same = [r for r in wrong if tab(r["src"][0]) is not None and tab(r["src"][0]) == tab(cid[r["it"]["source_chunk"]])]
    print(f"T. 표 청크(부표·별첨2 표) {len(table)}개 | synth에서 정답이 표 안에 있는 문항 {len(g)}, 그중 1위가 아닌 문항 {len(wrong)} ({', '.join(r['key'] + ':' + str(old[r['key']]) for r in wrong)}),"
          f" 그 오답에서 1위가 같은 표의 다른 청크인 문항 {len(same)} ({', '.join(r['key'] for r in same) or '없음'})")

    def t1(r):
        a, b = r["src"][0], r["src"][1]
        if a in table and b in table:
            return coverage(r["q"], r["b5"][1]["text"]) > coverage(r["q"], r["b5"][0]["text"])
        return False
    for nm, R in (("synth", S), ("대회", C)):
        print(f"  {nm}: 1위와 2위가 둘 다 표 청크인 문항 {sum(r['src'][0] in table and r['src'][1] in table for r in R)}, T1로 맞바꾸는 문항 {sum(t1(r) for r in R)}")
    newS = [list(zip([r["b5"][1], r["b5"][0]] + r["b5"][2:], [r["src"][1], r["src"][0]] + r["src"][2:])) if t1(r) else list(zip(r["b5"], r["src"])) for r in S]
    newC = [list(zip([r["b5"][1], r["b5"][0]] + r["b5"][2:], [r["src"][1], r["src"][0]] + r["src"][2:])) if t1(r) else list(zip(r["b5"], r["src"])) for r in C]
    fix, brk, _, _ = report("T1", S, newS, C, newC)
    if run and fix > brk:
        save(run, C, newC, "표 규칙 T1: 1·2위가 둘 다 표 청크이면 질문의 글자 2-gram을 더 많이 담은 쪽을 1위로")


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["a", "a2", "a3", "b", "t"])
ap.add_argument("--run")
a = ap.parse_args()
{"a": cmd_a, "a2": cmd_a2, "a3": cmd_a3, "b": cmd_b, "t": cmd_t}[a.cmd](a.run)
