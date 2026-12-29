import unittest

import pandas as pd

from discovery_engine.analysis import (
    BEHAVIORAL_FIELDS,
    behavioral_extraction_candidates,
    validate_extraction_payload,
)


def make_payload(record_id: str, source_text: str) -> dict:
    fields = {
        field: {
            "value": None,
            "evidence_excerpt": None,
            "evidence_type": "unknown",
        }
        for field in BEHAVIORAL_FIELDS
    }
    fields["ai_barrier_present"] = {
        "value": "unclear",
        "evidence_excerpt": None,
        "evidence_type": "unknown",
    }
    fields["user_behaviour"] = {
        "value": "split dinner costs",
        "evidence_excerpt": source_text,
        "evidence_type": "explicit",
    }
    return {
        "schema_version": "behavioral-extraction.v2",
        "record_id": record_id,
        "fields": fields,
    }


class BehavioralExtractionTests(unittest.TestCase):
    def test_candidate_filter_keeps_only_core_evidence_labels(self) -> None:
        records = pd.DataFrame(
            {
                "record_id": ["D1", "I1", "S1", "G1", "X1"],
                "relevance_label": [
                    "Direct",
                    "Indirect",
                    "Supporting",
                    "General",
                    "Irrelevant",
                ],
            }
        )

        candidates = behavioral_extraction_candidates(records)

        self.assertEqual(candidates["record_id"].tolist(), ["D1", "I1", "S1"])

    def test_valid_payload_requires_exact_source_excerpt(self) -> None:
        source = {
            "record_id": "A1",
            "text": "We split the dinner bill.",
            "text_type": "verbatim_review",
        }
        payload = make_payload("A1", source["text"])

        self.assertEqual(validate_extraction_payload(payload, source), [])

        payload["fields"]["user_behaviour"]["evidence_excerpt"] = (
            "We shared the dinner bill."
        )
        errors = validate_extraction_payload(payload, source)
        self.assertTrue(any("exact source-text substring" in error for error in errors))

    def test_unknown_field_must_not_claim_evidence(self) -> None:
        source = {
            "record_id": "A1",
            "text": "We split the dinner bill.",
            "text_type": "verbatim_review",
        }
        payload = make_payload("A1", source["text"])
        payload["fields"]["amount"] = {
            "value": None,
            "evidence_excerpt": "We split the dinner bill.",
            "evidence_type": "unknown",
        }

        errors = validate_extraction_payload(payload, source)

        self.assertTrue(any("unknown values must use null" in error for error in errors))

    def test_payload_record_id_must_match_source(self) -> None:
        source = {
            "record_id": "A1",
            "text": "We split the dinner bill.",
            "text_type": "verbatim_review",
        }

        errors = validate_extraction_payload(make_payload("A2", source["text"]), source)

        self.assertIn("record_id does not match the source record.", errors)

    def test_explicit_barrier_label_requires_exact_source_evidence(self) -> None:
        source = {
            "record_id": "A1",
            "text": "It was difficult to collect each person's share.",
            "text_type": "verbatim_review",
        }
        payload = make_payload("A1", source["text"])
        payload["fields"]["ai_barrier_present"] = {
            "value": "yes",
            "evidence_excerpt": "difficult to collect each person's share",
            "evidence_type": "explicit",
        }

        self.assertEqual(validate_extraction_payload(payload, source), [])

        payload["fields"]["ai_barrier_present"]["evidence_excerpt"] = (
            "hard to collect each person's share"
        )
        errors = validate_extraction_payload(payload, source)
        self.assertTrue(
            any(
                "ai_barrier_present: evidence excerpt is not an exact"
                in error
                for error in errors
            )
        )

    def test_explicit_no_barrier_requires_explicit_positive_evidence(self) -> None:
        source = {
            "record_id": "A1",
            "text": "Splitting the meal cost was easy and caused no problems.",
            "text_type": "verbatim_review",
        }
        payload = make_payload("A1", source["text"])
        payload["fields"]["ai_barrier_present"] = {
            "value": "no",
            "evidence_excerpt": "was easy and caused no problems",
            "evidence_type": "explicit",
        }

        self.assertEqual(validate_extraction_payload(payload, source), [])

        payload["fields"]["ai_barrier_present"] = {
            "value": "no",
            "evidence_excerpt": None,
            "evidence_type": "unknown",
        }
        errors = validate_extraction_payload(payload, source)
        self.assertTrue(errors)

    def test_missing_barrier_evidence_is_unclear_not_no(self) -> None:
        source = {
            "record_id": "A1",
            "text": "I paid for the meal.",
            "text_type": "verbatim_review",
            "friction_type": "unknown",
        }
        payload = make_payload("A1", source["text"])

        self.assertEqual(validate_extraction_payload(payload, source), [])
        self.assertEqual(
            payload["fields"]["ai_barrier_present"]["value"], "unclear"
        )

        payload["fields"]["ai_barrier_present"] = {
            "value": "no",
            "evidence_excerpt": None,
            "evidence_type": "unknown",
        }
        self.assertTrue(validate_extraction_payload(payload, source))


if __name__ == "__main__":
    unittest.main()
