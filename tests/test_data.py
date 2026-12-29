import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from discovery_engine.data import (
    DEFAULT_APPROVED_FILENAME,
    create_snapshot,
    resolve_approved_path,
)


def make_record(
    record_id: str,
    review_status: str,
    text: str = "We split the dinner bill.",
    quote: str = "We split the dinner bill.",
    source_url: str = "https://example.com/review",
) -> dict[str, str]:
    return {
        "record_id": record_id,
        "source_platform": "Google Play",
        "text": text,
        "source_url": source_url,
        "text_type": "verbatim_review",
        "relevance_label": "Direct",
        "evidence_quote": quote,
        "human_review_status": review_status,
        "processing_status": "PENDING",
        "ai_status": "PARSED",
        "qc_status": "PASSED",
    }


class DatasetSnapshotTests(unittest.TestCase):
    def test_pending_records_are_not_analysis_eligible(self) -> None:
        approved = pd.DataFrame([make_record("A1", "NOT_REQUIRED")])
        pending = pd.DataFrame([make_record("P1", "PENDING_REVIEW")])

        snapshot = create_snapshot(approved, pending, pd.DataFrame())

        self.assertEqual(snapshot.eligible["record_id"].tolist(), ["A1"])
        self.assertTrue(
            any("excluded from analysis" in warning for warning in snapshot.warnings)
        )

    def test_quote_must_match_source_text_exactly(self) -> None:
        approved = pd.DataFrame(
            [make_record("A1", "NOT_REQUIRED", quote="We split a bill.")]
        )

        snapshot = create_snapshot(approved, pd.DataFrame(), pd.DataFrame())

        self.assertEqual(snapshot.invalid_quote_count, 1)
        self.assertTrue(
            any("not exact substrings" in issue for issue in snapshot.errors)
        )

    def test_reused_source_links_and_processing_status_are_visible(self) -> None:
        approved = pd.DataFrame(
            [
                make_record("A1", "NOT_REQUIRED"),
                make_record("A2", "NOT_REQUIRED"),
            ]
        )

        snapshot = create_snapshot(approved, pd.DataFrame(), pd.DataFrame())

        self.assertEqual(snapshot.source_url_count, 1)
        self.assertTrue(
            any("distinct source URLs" in warning for warning in snapshot.warnings)
        )
        self.assertFalse(
            any("pending processing_status" in warning for warning in snapshot.warnings)
        )

    def test_approved_pending_status_is_not_a_warning_when_ai_and_qc_completed(self) -> None:
        approved = pd.DataFrame(
            [make_record("A1", "NOT_REQUIRED")]
        )

        snapshot = create_snapshot(approved, pd.DataFrame(), pd.DataFrame())

        self.assertFalse(
            any("pending processing_status" in warning for warning in snapshot.warnings)
        )
        self.assertEqual(snapshot.eligible["record_id"].tolist(), ["A1"])

    def test_pending_processing_status_warns_when_ai_or_qc_is_not_completed(self) -> None:
        record = make_record("A1", "NOT_REQUIRED")
        record["ai_status"] = "FAILED"
        approved = pd.DataFrame([record])

        snapshot = create_snapshot(approved, pd.DataFrame(), pd.DataFrame())

        self.assertTrue(
            any(
                "AI/QC outcomes do not confirm completed processing"
                in warning
                for warning in snapshot.warnings
            )
        )

    def test_approved_filename_environment_override_is_used(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "DISCOVERY_APPROVED_FILENAME":
                    "GPay_Approved_Research_677_Provenance_Documented.csv"
            },
        ):
            path = resolve_approved_path(Path("research-data"))

        self.assertEqual(
            path,
            Path("research-data")
            / "GPay_Approved_Research_677_Provenance_Documented.csv",
        )

    def test_approved_filename_falls_back_when_environment_is_unset_or_blank(self) -> None:
        for configured in (None, ""):
            environment = (
                {}
                if configured is None
                else {"DISCOVERY_APPROVED_FILENAME": configured}
            )
            with patch.dict("os.environ", environment, clear=True):
                path = resolve_approved_path(Path("research-data"))
            self.assertEqual(
                path, Path("research-data") / DEFAULT_APPROVED_FILENAME
            )

    def test_approved_filename_rejects_directory_components(self) -> None:
        with patch.dict(
            "os.environ",
            {"DISCOVERY_APPROVED_FILENAME": "..\\outside.csv"},
        ):
            with self.assertRaisesRegex(ValueError, "must be a filename"):
                resolve_approved_path(Path("research-data"))


if __name__ == "__main__":
    unittest.main()
