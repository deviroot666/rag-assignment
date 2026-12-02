"""대회 사이트 기준 정답 판정 (gold_text 2-gram multiset 포함 비율 >= 0.7, passage 하나 단위, 앞 500자만 사용)."""
import unicodedata
from collections import Counter

THRESHOLD = 0.7
MAX_PASSAGE = 500


def normalize(text: str) -> str:
    """NFKC 정규화 후 공백·문장부호(유니코드 범주 Z*, P*, 제어문자) 제거."""
    t = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in t if unicodedata.category(ch)[0] not in ("Z", "P", "C"))


def bigrams(text: str) -> Counter:
    t = normalize(text)
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def coverage(gold_text: str, passage: str) -> float:
    """gold 2-gram 중 passage(앞 500자)에 포함된 비율 (중복 반영, multiset)."""
    g = bigrams(gold_text)
    total = sum(g.values())
    if total == 0:
        return 0.0
    p = bigrams(passage[:MAX_PASSAGE])
    hit = sum(min(c, p[b]) for b, c in g.items())
    return hit / total


def is_correct(gold_text: str, passage: str, threshold: float = THRESHOLD) -> bool:
    return coverage(gold_text, passage) >= threshold - 1e-12
