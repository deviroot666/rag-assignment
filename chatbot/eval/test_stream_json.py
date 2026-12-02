"""AnswerStreamer 단위 테스트: 어떤 위치에서 조각이 잘려도 answer 값이 정확히 복원되는지 확인한다.
python eval/test_stream_json.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stream_json import AnswerStreamer  # noqa: E402

CASES = [
    "임플란트는 연간 1회까지 지급됩니다.",
    "첫 줄\n- 불릿 하나\n- 불릿 둘",
    '따옴표 "인용" 과 역슬래시 \\ 가 있다',
    "이모지 😀 와 한글 ㄱㄴㄷ, 탭\t끝",
    "",
]


def main():
    random.seed(7)
    bad = 0
    for ans in CASES:
        # answer_status가 answer보다 앞에 오고, 뒤에 다른 필드가 오는 실제 스키마 순서를 흉내 낸다
        raw = json.dumps({"condition_checks": ['x "answer": y'], "answer_status": "answered", "answer": ans,
                          "citations": [], "follow_up_question": "", "state_update": {}}, ensure_ascii=random.random() < 0.5)
        for trial in range(200):
            cuts = sorted(random.sample(range(1, len(raw)), k=min(8, len(raw) - 1)))
            parts = [raw[a:b] for a, b in zip([0] + cuts, cuts + [len(raw)])]
            st = AnswerStreamer()
            got = "".join(st.feed(p) for p in parts)
            if got != ans:
                bad += 1
                print("불일치", repr(ans), "->", repr(got))
                break
    print("OK" if bad == 0 else f"실패 {bad}건")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
