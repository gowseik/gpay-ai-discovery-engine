import unittest

import pandas as pd

from discovery_engine.review import (
    export_golden_reviews,
    export_pending_reviews,
    validate_golden_annotation,
    validate_pending_decision,
)


class HumanReviewTests(unittest.TestCase):
    def test_golden_barrier_excerpt_must_match_exactly(self) -> None:
        annotation = {
            "human_relevance_label": "Direct",
            "human_barrier_present": "Yes",
            "human_barrier_excerpt": "couldn't settle",
            "reviewer_notes": "",
        }
        self.assertEqual(
            validate_golden_annotation(
                "We couldn't settle the bill.", annotation
            ),
            [],
        )
        annotation["human_barrier_excerpt"] = "could not settle"
        self.assertIn(
            "Barrier evidence excerpt must exactly match the source text.",
            validate_golden_annotation("We couldn't settle the bill.", annotation),
        )

    def test_golden_export_keeps_template_immutable(self) -> None:
        template = pd.DataFrame(
            [
                {
                    "record_id": "G1",
                    "text": "We split a bill.",
                    "human_relevance_label": "",
                    "human_barrier_present": "",
                    "human_barrier_excerpt": "",
                    "reviewer_notes": "",
                }
            ]
        )
        before = template.copy(deep=True)
        exported = export_golden_reviews(
            template,
            {
                "G1": {
                    "human_relevance_label": "Direct",
                    "human_barrier_present": "No",
                    "human_barrier_excerpt": "",
                    "reviewer_notes": "No obstacle described.",
                }
            },
        )

        self.assertEqual(template.to_dict(), before.to_dict())
        self.assertEqual(exported.loc[0, "human_relevance_label"], "Direct")

    def test_pending_decision_requires_reviewer_and_reason(self) -> None:
        errors = validate_pending_decision(
            "General", "Approve current label", "", "", "", False
        )
        self.assertIn("Reviewer name is required.", errors)
        self.assertIn("Review reason is required.", errors)
        self.assertTrue(any("Verify the original source" in error for error in errors))

    def test_pending_export_is_separate_and_records_decision(self) -> None:
        queue = pd.DataFrame(
            [
                {
                    "record_id": "P1",
                    "source_platform": "Reddit",
                    "source_url": "https://example.com/post",
                    "text_type": "paraphrased_summary",
                    "text": "Summary text",
                    "relevance_label": "General",
                }
            ]
        )
        before = queue.copy(deep=True)
        exported = export_pending_reviews(
            queue,
            {
                "P1": {
                    "review_decision": "Correct current label",
                    "human_relevance_label": "Direct",
                    "reviewer": "Reviewer",
                    "review_reason": "Original source confirms direct behavior.",
                    "source_verified": True,
                }
            },
        )

        self.assertEqual(queue.to_dict(), before.to_dict())
        self.assertEqual(exported.loc[0, "review_decision"], "CORRECTED")
        self.assertEqual(exported.loc[0, "human_relevance_label"], "Direct")
        self.assertEqual(exported.loc[0, "source_verified"], "true")


if __name__ == "__main__":
    unittest.main()
