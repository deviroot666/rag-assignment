"""더 큰 심판 시험: Qwen/Qwen3-Reranker-4B를 4bit 양자화(bitsandbytes)로 6GB GPU에 올려, run73의 1·2위 중 어느 쪽이 맞는지 가리게 한다. API 없음, seed 42.
 1) 채점 방식 검증: 같은 수동 채점(대화 템플릿 + yes/no 로짓 차이)으로 0.6B를 돌려 저장된 0.6B 점수(sentence-transformers CrossEncoder)와 맞는지 확인
 2) synth에서 nano 1위와 base 1위가 다르고 한쪽만 정답인 문항: 4B가 맞는 쪽을 고른 비율 vs 배치 c
 3) 기준(배치 c보다 10%p 이상 높음)을 넘으면 G1 방식 고침/깸, 채택 기준(고침 ≥ 2×깸)을 넘으면 --run 으로 대회 파일
사용: python -m eval.v3_judge4b [--run run98]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
CONTEST = HERE.parent
sys.path.insert(0, str(CONTEST))
sys.stdout.reconfigure(encoding="utf-8")
from eval.build_v2 import CHUNKS, META, V2  # noqa: E402
from eval.c2_c3 import TEMPLATE  # noqa: E402
from eval.evaluate import load_clause_ranges, passage_ok  # noqa: E402
from eval.fill import clean_ext  # noqa: E402
from eval.make_run01 import check_format  # noqa: E402
from eval.path_index import _prefix  # noqa: E402
from eval.v3_judge import aux73, build, ranks_of, summary  # noqa: E402

BIG = "Qwen/Qwen3-Reranker-4B"
SMALL = "Qwen/Qwen3-Reranker-0.6B"


def doc_of(ci):
    return _prefix(META[ci], "path") + clean_ext(CHUNKS[ci]["text"][:500]).strip()


def make_scorer(name, four_bit):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(42)
    cfg = json.loads(Path(hf_hub_download(name, "1_LogitScore/config.json")).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if four_bit:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda()
    model.eval()
    yes, no = cfg["true_token_id"], cfg["false_token_id"]

    def score(pairs):
        out = []
        with torch.inference_mode():
            for q_, d_ in pairs:
                enc = tok(TEMPLATE.format(q=q_, d=d_), return_tensors="pt", add_special_tokens=False).to("cuda")
                lg = model(**enc).logits[0, -1].float()
                out.append(float(lg[yes] - lg[no]))
        return out
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--skip-check", action="store_true")
    a = ap.parse_args()
    import torch
    ranges = load_clause_ranges()
    aux = aux73("synth")
    base_res = build("synth", aux=aux)
    base = ranks_of(base_res, ranges)
    if not a.skip_check:
        sm = make_scorer(SMALL, False)
        chk = [(key, q, info["src"][0]["ci"]) for key, q, _, _, info in base_res if info["differ"] and info["src"][0] is not None][:12]
        chk = [c for c in chk if f"{c[0]}|{c[2]}" in aux.store["qwen"]]
        got = sm([(q, doc_of(ci)) for _, q, ci in chk])
        ref = [aux.store["qwen"][f"{k}|{ci}"] for k, _, ci in chk]
        print(f"수동 채점 검증(0.6B): 저장 점수와의 최대 차이 {max(abs(x - y) for x, y in zip(got, ref)):.3f} ({len(chk)}쌍) 예: {[(round(x, 2), round(y, 2)) for x, y in zip(got[:3], ref[:3])]}", flush=True)
        del sm
        torch.cuda.empty_cache()
    t0 = time.time()
    big = make_scorer(BIG, True)
    print(f"4B 4bit 로딩 {time.time() - t0:.0f}초, GPU 사용 {torch.cuda.memory_allocated() / 2**30:.2f}GB", flush=True)
    store_f = V2 / "qwen4b_synth.json"
    store = json.loads(store_f.read_text(encoding="utf-8")) if store_f.exists() else {}
    jobs = []
    for key, q, _, _, info in base_res:
        a_, b_ = info["src"]
        if info["differ"] and a_ is not None and b_ is not None:
            jobs += [(key, q, a_["ci"]), (key, q, b_["ci"])]
    todo = [j for j in jobs if f"{j[0]}|{j[2]}" not in store]
    t0 = time.time()
    for n, (k, q, ci) in enumerate(todo, 1):
        store[f"{k}|{ci}"] = big([(q, doc_of(ci))])[0]
        if n % 20 == 0 or n == len(todo):
            store_f.write_text(json.dumps(store), encoding="utf-8")
            print(f"  4B 채점 {n}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
    # 한쪽만 정답인 문항에서 맞는 쪽을 고른 비율
    one = right = c_right = 0
    for key, q, it, t5, info in base_res:
        a_, b_ = info["src"]
        if not info["differ"] or a_ is None or b_ is None:
            continue
        ok_a, ok_b = passage_ok(it, t5[0], ranges), passage_ok(it, t5[1], ranges)
        if ok_a != ok_b:
            one += 1
            c_right += ok_a
            pick_b = store[f"{key}|{b_['ci']}"] > store[f"{key}|{a_['ci']}"]
            right += (pick_b and ok_b) or (not pick_b and ok_a)
    print(f"nano 1위 ≠ base 1위이고 run73의 1·2위 중 한쪽만 정답인 문항 {one}개: 4B가 맞는 쪽을 고른 수 {right} ({right / max(1, one):.0%}) | 배치 c {c_right} ({c_right / max(1, one):.0%})")
    ok = right / max(1, one) >= c_right / max(1, one) + 0.10
    print("기준(배치 c보다 10%p 이상 높음):", "충족" if ok else "미달 → G1 적용하지 않음")
    res = {"one_sided": one, "judge_right": right, "c_right": c_right, "pass": bool(ok)}
    if ok:
        aux.store["qwen"] = store  # G1 심판 점수를 4B로 교체
        g1 = build("synth", judge="g1", aux=aux)
        fix, brk = summary("G1 (4B 심판)", ranks_of(g1, ranges), base)
        res.update(fix=fix, brk=brk)
        if a.run and fix >= 2 * brk and fix > 0:
            caux = aux73("contest")
            cbase = build("contest", aux=caux)
            cstore_f = V2 / "qwen4b_contest.json"
            cstore = json.loads(cstore_f.read_text(encoding="utf-8")) if cstore_f.exists() else {}
            for key, q, _, _, info in cbase:
                a_, b_ = info["src"]
                if info["differ"] and a_ is not None and b_ is not None:
                    for p in (a_, b_):
                        if f"{key}|{p['ci']}" not in cstore:
                            cstore[f"{key}|{p['ci']}"] = big([(q, doc_of(p["ci"]))])[0]
            cstore_f.write_text(json.dumps(cstore), encoding="utf-8")
            caux.store["qwen"] = cstore
            cres = build("contest", judge="g1", aux=caux)
            out = [{"id": key, "question": q, "contexts": [p["text"][:500] for p in t5]} for key, q, _, t5, _ in cres]
            d = CONTEST / "runs" / a.run
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"submission_{a.run}.json"
            assert not path.exists(), "이미 있는 제출 파일은 덮어쓰지 않는다"
            path.write_text(json.dumps({"results": out}, ensure_ascii=False, indent=2), encoding="utf-8")
            errs, size = check_format(path)
            r73 = json.loads((CONTEST / "runs/run73/submission_run73.json").read_text(encoding="utf-8"))["results"]
            print(f"{a.run} 형식 검사:", "통과" if not errs else errs[:5], f"({size / 1024:.0f}KB) | run73 대비 1위가 달라진 문항 {sum(x['contexts'][0] != y['contexts'][0] for x, y in zip(out, r73))}/250")
            (d / "config.json").write_text(json.dumps({"run": a.run, "기준": "run73", "변경": "G1 심판을 Qwen3-Reranker-4B(4bit)로", "명령": "python -m eval.v3_judge4b --run " + a.run, "seed": 42, "API": "사용 안 함"},
                                                      ensure_ascii=False, indent=2), encoding="utf-8")
    (V2 / "judge4b_result.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
