import unittest

from backend.composer import rules_compose


class LetterComposerTests(unittest.TestCase):
    def test_spells_common_words_and_answers(self):
        self.assertEqual(rules_compose("W H O"), "Who?")
        self.assertEqual(rules_compose("Y O U"), "You.")
        self.assertEqual(rules_compose("T H A N K Y O U"), "Thank you.")
        self.assertEqual(rules_compose("I L O V E Y O U"), "I love you.")

    def test_combines_spelled_words_into_a_question(self):
        self.assertEqual(rules_compose("W H O Y O U"), "Who are you?")


if __name__ == "__main__":
    unittest.main()
