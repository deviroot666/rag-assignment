"""Claude API 비용 계산(챗봇 평가용). 단가는 USD / 1M 토큰.
출처: fde/eval/pricing.py의 Haiku 5.5 단가표 (https://platform.claude.com/docs/en/about-claude/pricing, 2026-11-21 확인). 바뀌면 여기와 확인 날짜를 고친다.
"""
LONG_PROMPT_TOKENS = 100_000  # 요청 1건의 프롬프트가 이 값을 넘으면 high 단가

PRICES = {
    "claude-haiku-5-5": {
        "low": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
        "high": {"input": 0.50, "cache_write": 0.625, "cache_read": 0.05, "output": 2.50},
    },
}


def call_cost_usd(model, t):
    """trace 항목 1건(in, out, cache_read, cache_write)의 비용(USD)."""
    if model not in PRICES:
        raise ValueError(f"단가를 모르는 모델입니다: {model}")
    prompt = t["in"] + t["cache_write"] + t["cache_read"]
    rate = PRICES[model]["high" if prompt > LONG_PROMPT_TOKENS else "low"]
    return (t["in"] * rate["input"] + t["cache_write"] * rate["cache_write"]
            + t["cache_read"] * rate["cache_read"] + t["out"] * rate["output"]) / 1_000_000
