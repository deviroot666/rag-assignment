"""판정 함수 단위 테스트: python -m unittest eval.test_judge (contest 폴더에서)"""
import unittest

from eval.judge import coverage, is_correct


class JudgeTest(unittest.TestCase):
    def test_정답_포함(self):
        gold = "보험금을 지급하지 않는 사유"
        passage = "제3조 보험금을 지급하지 않는 사유는 다음과 같습니다."
        self.assertEqual(coverage(gold, passage), 1.0)
        self.assertTrue(is_correct(gold, passage))

    def test_공백_문장부호_무시(self):
        self.assertTrue(is_correct("가나다라 마바", "가 나, 다라마바."))

    def test_경계값_0점7(self):
        # gold 2-gram 11개 중 7개 포함 -> 0.636 (오답), 8개 -> 0.727 (정답)
        gold = "abcdefghijkl"  # 2-gram 11개
        self.assertAlmostEqual(coverage(gold, "abcdefgh"), 7 / 11)
        self.assertFalse(is_correct(gold, "abcdefgh"))
        self.assertTrue(is_correct(gold, "abcdefghi"))
        # 정확히 0.7: gold 10개 2-gram 중 7개 -> 정답(이상)
        gold10 = "abcdefghijk"  # 10개
        self.assertAlmostEqual(coverage(gold10, "abcdefgh"), 0.7)
        self.assertTrue(is_correct(gold10, "abcdefgh"))

    def test_500자_초과는_잘림(self):
        gold = "특별한근거문장입니다"
        passage = "ㅋ" * 500 + gold
        self.assertFalse(is_correct(gold, passage))
        self.assertTrue(is_correct(gold, gold + "ㅋ" * 600))

    def test_multiset_중복반영(self):
        # gold의 'aa' 2개 중 passage에 1개뿐이면 절반만 인정
        self.assertAlmostEqual(coverage("aaa", "aa"), 0.5)


if __name__ == "__main__":
    unittest.main()
