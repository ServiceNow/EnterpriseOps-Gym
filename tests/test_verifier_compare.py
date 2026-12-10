import unittest

from benchmark.verifier import VerifierEngine


class CompareValuesTest(unittest.TestCase):
    def setUp(self):
        self.engine = VerifierEngine({}, llm_client=None)

    def passed(self, actual, expected, comparison_type="equals"):
        return self.engine._compare_values(actual, expected, comparison_type)["passed"]

    def test_numeric_string_expected_matches_number(self):
        # Issue #28: dataset stores "1" while the sql-runner returns 1.
        self.assertTrue(self.passed(1, "1"))
        self.assertTrue(self.passed(42, "42"))
        self.assertTrue(self.passed(42.0, "42"))
        self.assertTrue(self.passed(42, "42.0"))
        self.assertTrue(self.passed(-3, "-3"))
        self.assertFalse(self.passed(2, "1"))
        self.assertFalse(self.passed(0, "1"))

    def test_numeric_string_ordering(self):
        self.assertTrue(self.passed(1, "0", "greater_than"))
        self.assertFalse(self.passed(0, "0", "greater_than"))
        self.assertTrue(self.passed(1, "2", "less_than"))
        self.assertFalse(self.passed(2, "2", "less_than"))

    def test_numeric_string_actual_matches_number(self):
        self.assertTrue(self.passed("5", 5))
        self.assertTrue(self.passed("6", 5, "greater_than"))

    def test_existing_behaviour_unchanged(self):
        self.assertTrue(self.passed(1, 1))
        self.assertTrue(self.passed("open", "open"))
        self.assertFalse(self.passed("open", "closed"))
        self.assertTrue(self.passed("in_progress", "progress", "contains"))
        # Two strings are compared as strings, never as numbers.
        self.assertTrue(self.passed("0123", "0123"))
        self.assertFalse(self.passed("0123", "123"))

    def test_non_numeric_strings_not_coerced(self):
        for text in (
            "",
            " 1",
            "1 ",
            "1e3",
            "nan",
            "inf",
            "0x10",
            "1,000",
            "+1",
            "True",
        ):
            with self.subTest(text=text):
                self.assertFalse(self.passed(1, text))

    def test_bool_is_not_treated_as_number(self):
        self.assertFalse(self.passed(True, "1"))
        self.assertFalse(self.passed(False, "0"))
        self.assertFalse(self.passed("1", True))

    def test_incomparable_types_still_fail_cleanly(self):
        self.assertFalse(self.passed(1, "abc", "greater_than"))
        self.assertFalse(self.passed(None, "1"))


if __name__ == "__main__":
    unittest.main()
