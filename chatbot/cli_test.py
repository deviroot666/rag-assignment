"""터미널 멀티턴 점검: python cli_test.py [고객ID]"""
import json
import sys

import pipeline
import retriever

retriever.warmup()
cid = sys.argv[1] if len(sys.argv) > 1 else "C001"
session = {"state": pipeline.new_session_state(), "memory": []}
print("질문을 입력하세요 (빈 줄이면 종료)")
while True:
    q = input("\n상담사> ").strip()
    if not q:
        break
    r = pipeline.run_turn(session, q, cid)
    print(f"[재작성] {r['standalone']} | [의도] {r['intent']} | [판정] {r['judge'] and r['judge']['score']} | [상태] {r['status']} | {r['latency']}s")
    print(r["answer"] or r["follow_up"])
    for c in r["citations"]:
        print(f"  - p.{c['page']} {c['clause']} {'✓' if c['verified'] else '?'} {c['quote']}")
    print("[상태]", json.dumps(r["state"], ensure_ascii=False))
