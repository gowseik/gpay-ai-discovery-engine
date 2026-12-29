import unittest

from discovery_engine.scoring import (
    DEFAULT_WEIGHTS,
    calculate_reach_share,
    calculate_weighted_score,
)


class OpportunityScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scores = {factor: 5 for factor in DEFAULT_WEIGHTS}
        self.rationales = {
            "business_metric_link": "Reviewed relationship to seven-day settlement.",
            "confidence_after_validation": "Supported by reviewed evidence.",
        }

    def test_default_weights_and_maximum_scores_return_one_hundred(self) -> None:
        result = calculate_weighted_score(
            self.scores,
            DEFAULT_WEIGHTS,
            owner="Product Manager",
            rationales=self.rationales,
        )

        self.assertEqual(result, 100.0)

    def test_rejects_weights_that_do_not_total_one_hundred(self) -> None:
        weights = dict(DEFAULT_WEIGHTS)
        weights["reach"] = 20

        with self.assertRaisesRegex(ValueError, "must total 100"):
            calculate_weighted_score(
                self.scores,
                weights,
                owner="Product Manager",
                rationales=self.rationales,
            )

    def test_judgment_factors_require_owner_and_rationale(self) -> None:
        rationales = dict(self.rationales)
        rationales["business_metric_link"] = ""

        with self.assertRaisesRegex(ValueError, "rationale is required"):
            calculate_weighted_score(
                self.scores,
                DEFAULT_WEIGHTS,
                owner="Product Manager",
                rationales=rationales,
            )

    def test_owner_must_be_a_nonblank_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "owner is required"):
            calculate_weighted_score(
                self.scores,
                DEFAULT_WEIGHTS,
                owner=None,
                rationales=self.rationales,
            )

    def test_reach_share_uses_explicit_eligible_denominator(self) -> None:
        self.assertAlmostEqual(calculate_reach_share(25, 100), 25.0)
        with self.assertRaisesRegex(ValueError, "denominator"):
            calculate_reach_share(2, 0)
        with self.assertRaisesRegex(ValueError, "between zero"):
            calculate_reach_share(4, 3)


if __name__ == "__main__":
    unittest.main()
