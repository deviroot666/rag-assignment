"""U4: 제출 파일 전수 검사(CPU, API 없음). runs/_send/ 안의 모든 json을 본다.
 1) JSON 규격·문항 250개(q001~q250)·passage 5개·500자 이하·파일 3MB 이하 (대회 형식 검사와 같음)
 2) 특약이 감지된 문항의 1위 passage가 그 특약 쪽 범위인지 (passage에 담긴 원문 청크를 찾아 쪽 번호로 판정)
 3) 한 문항의 5개 passage가 서로 70% 미만으로 겹치는지 (글자 2-gram 교집합 / 짧은 쪽)
실패한 파일은 runs/_send/_held/ 로 옮긴다(--move). 결과는 화면에만 출력.
사용: python -m eval.u4_check [--move]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.clause_filter import detect_fuzzy  # noqa: E402
from eval.fill import _load, clean_ext, clean_text  # noqa: E402
from eval.judge import bigrams  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402

chunks, _ = _load()
FORMS = [[(f(c["text"]).strip(), int(c["page"])) for c in chunks] for f in (clean_ext, clean_text, lambda t: t)]
FORMS = [[(t, p) for t, p in form if len(t) >= 40] for form in FORMS]


def pages_of(passage):
    """passage 안에 통째로 들어 있는 원문 청크들의 쪽 번호(가장 긴 것 우선). 못 찾으면 빈 목록."""
    for form in FORMS:
        hit = [(len(t), p) for t, p in form if t in passage]
        if hit:
            return [p for _, p in sorted(hit, reverse=True)]
    return []


def overlap(a, b):
    x, y = bigrams(a), bigrams(b)
    return sum(min(c, y[k]) for k, c in x.items()) / max(1, min(sum(x.values()), sum(y.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--move", action="store_true")
    a = ap.parse_args()
    send = CONTEST / "runs" / "_send"
    held = send / "_held"
    for f in sorted(send.glob("*.json")):
        try:
            errs, size = check_format(f)
            res = json.loads(f.read_text(encoding="utf-8"))["results"]
        except Exception as e:  # JSON 규격 실패
            print(f"{f.name}: JSON 읽기 실패 {type(e).__name__}")
            errs, res, size = ["JSON"], [], 0
        bad_clause, unk, ov_q, ov_pairs, ov12 = [], 0, 0, 0, 0
        for r in res:
            secs = detect_fuzzy(r["question"])
            if secs:
                pg = pages_of(r["contexts"][0])
                if not pg:
                    unk += 1
                elif not any(s["start"] <= p <= s["end"] for s in secs for p in pg[:1]):
                    bad_clause.append(r["id"])
            c = r["contexts"]
            pairs = [(i, j) for i in range(len(c)) for j in range(i + 1, len(c)) if overlap(c[i], c[j]) >= 0.7]
            ov_q += bool(pairs)
            ov_pairs += len(pairs)
            ov12 += (0, 1) in pairs
        fmt_ok = not errs
        ok = fmt_ok and not bad_clause and ov_q == 0
        print(f"{f.name}: 형식 {'통과' if fmt_ok else errs[:3]} ({size / 1024:.0f}KB) | 특약 감지 문항의 1위가 범위 밖 {len(bad_clause)}{bad_clause[:5] if bad_clause else ''} (원문 청크 못 찾음 {unk})"
              f" | 70% 이상 겹치는 passage 쌍이 있는 문항 {ov_q} (쌍 {ov_pairs}, 그중 1·2위 {ov12}) → {'통과' if ok else '실패'}")
        if a.move and not ok:
            held.mkdir(exist_ok=True)
            f.rename(held / f.name)


if __name__ == "__main__":
    main()
