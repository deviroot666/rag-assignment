"""파서 차이 점검: policy.pdf를 docling(CPU, OCR·VLM 없이 기본 파이프라인)으로 파싱해 쪽별 텍스트를 pymupdf4llm 기반 청크 텍스트와 비교한다. 파일(제출용)은 만들지 않는다.
비교: 채점 규칙대로 정규화(NFKC, 공백·문장부호 제거)한 글자 2-gram의 포함률(중복 개수 반영)을 양방향으로.
사용(docling이 있는 가상환경): ..\\venv\\Scripts\\python.exe -m eval.docling_cmp parse   → eval/docling_pages.json
                               ..\\venv\\Scripts\\python.exe -m eval.docling_cmp report
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE / "docling_pages.json"


def parse():
    import time
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    opt = PdfPipelineOptions()
    opt.do_ocr = False
    opt.do_table_structure = True
    opt.accelerator_options = AcceleratorOptions(num_threads=6, device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opt)})
    t0 = time.time()
    doc = conv.convert(str(CONTEST / "policy.pdf")).document
    pages = {}
    for no in sorted(doc.pages):
        pages[str(no)] = doc.export_to_markdown(page_no=no)
    OUT.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print(f"docling 파싱 {len(pages)}쪽, {time.time() - t0:.0f}초 → {OUT.name}")


def report():
    from collections import Counter
    import fitz
    from eval.fill import clean_ext
    from eval.judge import bigrams as _bg
    bigrams = lambda t: _bg(clean_ext(t))  # noqa: E731  제출 본문과 같은 정리(<br>, |, 표 구분선 등 제거)를 양쪽에 적용한 뒤 비교
    dl = {int(k): v for k, v in json.loads(OUT.read_text(encoding="utf-8")).items()}
    chunks = json.loads((HERE / "chunks_baseline.json").read_text(encoding="utf-8"))
    pm = {}
    for c in chunks:  # 같은 쪽 청크를 이어 붙인다(100자 겹침은 2-gram 개수에서 뺄 수 없어 포함 여부만 영향)
        pm.setdefault(int(c["page"]), []).append(c["text"])

    def cov(a, b):
        t = sum(a.values())
        return sum(min(n, b[k]) for k, n in a.items()) / t if t else 1.0
    rows = {}
    for p in sorted(dl):
        a = bigrams(dl[p])
        b = Counter()
        for t in pm.get(p, []):
            for k, n in bigrams(t).items():
                b[k] = max(b[k], n) if False else b[k] + n
        # pymupdf4llm 쪽은 청크 겹침 때문에 개수가 부풀 수 있어, 반대 방향은 집합 기준으로도 본다
        rows[p] = (cov(a, b), len(set(b) & set(a)) / len(set(b)) if b else 1.0, sum(a.values()), "|" in "".join(pm.get(p, [])) and "---" in "".join(pm.get(p, [])))
    low = [p for p, r in rows.items() if r[0] < 0.9]
    low_rev = [p for p, r in rows.items() if r[1] < 0.9]
    print(f"쪽 수 {len(rows)} | docling 2-gram이 pymupdf4llm에 포함되는 비율 평균 {sum(r[0] for r in rows.values()) / len(rows):.3f}, 0.9 미만 {len(low)}쪽 | 반대 방향(pymupdf4llm → docling, 2-gram 종류 기준) 평균 {sum(r[1] for r in rows.values()) / len(rows):.3f}, 0.9 미만 {len(low_rev)}쪽")
    print("docling → pymupdf4llm 0.9 미만 쪽:", ", ".join(f"{p}({rows[p][0]:.2f}{', 표' if rows[p][3] else ', 본문'}{', 글자 적음' if rows[p][2] < 200 else ''})" for p in low))
    print("pymupdf4llm → docling 0.9 미만 쪽:", ", ".join(f"{p}({rows[p][1]:.2f}{', 표' if rows[p][3] else ', 본문'})" for p in low_rev))
    print(f"38쪽: {rows[38][0]:.3f} / {rows[38][1]:.3f} | 78쪽: {rows[78][0]:.3f} / {rows[78][1]:.3f} (docling→pymupdf4llm / 반대)")
    # run106 passage가 그런 쪽에 있는 문항 수: passage의 원문 청크 쪽 번호
    bad = set(low) | set(low_rev)
    f = HERE / "run106_pages.json"
    if f.exists():
        pg = json.loads(f.read_text(encoding="utf-8"))
        print(f"대회 250문항 중 run106의 1위 passage가 0.9 미만 쪽(어느 방향이든, {len(bad)}쪽)에 있는 문항 {sum(v[0] in bad for v in pg.values())}, 5칸 중 하나라도 {sum(any(x in bad for x in v) for v in pg.values())}"
              f" | docling→pymupdf4llm 방향만({len(low)}쪽): 1위 {sum(v[0] in set(low) for v in pg.values())}, 5칸 {sum(any(x in set(low) for x in v) for v in pg.values())}")
    # PDF 자체 목차와 고친 위계 위치 비교
    toc = fitz.open(str(CONTEST / "policy.pdf")).get_toc()
    print(f"PDF 자체 목차(get_toc) 항목 {len(toc)}개" + ("" if toc else " → 목차가 없어 비교할 수 없음"))
    if toc:
        import re
        meta = json.loads((HERE / "chunks_meta_v2.json").read_text(encoding="utf-8"))
        norm = lambda s: re.sub(r"[\s\W_]+", "", s)  # noqa: E731
        ent = sorted((pg_, lvl, title) for lvl, title, pg_ in toc)
        print("  목차 예시:", ent[:6])
        diff = cmp = 0
        for m in meta:
            last = [t for p, lvl, t in ent if p <= m["page"]]
            if not last or not (m["jo"] or m["gwan"]):
                continue
            cmp += 1
            # 그 쪽 이전 마지막 목차 항목과 같은 쪽의 항목들 중 하나라도 청크의 조·관 이름과 맞는가
            near = [t for p, lvl, t in ent if p == m["page"]] + last[-1:]
            lab = norm(m["jo"] or m["gwan"])
            diff += not any(lab[:8] in norm(t) or norm(t)[:8] in lab for t in near)
        print(f"  조·관 이름이 있는 청크 {cmp}개 중, 같은 쪽 또는 직전 목차 항목과 이름이 맞지 않는 청크 {diff}개")


if __name__ == "__main__":
    {"parse": parse, "report": report}[sys.argv[1]]()
