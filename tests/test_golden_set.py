import unittest

import pandas as pd

from discovery_engine.golden_set import create_golden_set


class GoldenSetTests(unittest.TestCase):
    def setUp(self) -> None:
        labels = ["Direct", "Indirect", "General", "Irrelevant", "Supporting"]
        self.records = pd.DataFrame(
            [
                {
                    "record_id": f"{label}-{index}",
                    "source_platform": "Google Play",
                    "published_at": "2026-01-01",
                    "source_url": "https://example.com/review",
                    "text_type": "verbatim_review",
                    "text": f"Review text {label} {index}",
                    "relevance_label": label,
                }
                for label in labels
                for index in range(20)
            ]
        )

    def test_sample_is_reproducible_blind_and_covers_every_label(self) -> None:
        first = create_golden_set(self.records, sample_size=10, seed=7)
        second = create_golden_set(self.records, sample_size=10, seed=7)

        self.assertEqual(first["record_id"].tolist(), second["record_id"].tolist())
        self.assertEqual(len(first), 10)
        self.assertNotIn("relevance_label", first.columns)
        self.assertTrue(first["human_relevance_label"].eq("").all())
        self.assertTrue(first["human_barrier_present"].eq("").all())
        self.assertEqual(first["record_id"].str.split("-").str[0].nunique(), 5)

    def test_sample_rejects_unknown_relevance_labels(self) -> None:
        records = self.records.copy()
        records.loc[0, "relevance_label"] = "Other"

        with self.assertRaisesRegex(ValueError, "unrecognized relevance labels"):
            create_golden_set(records, sample_size=10)


if __name__ == "__main__":
    unittest.main()
