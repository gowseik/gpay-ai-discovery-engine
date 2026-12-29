import csv
import io
import json
import unittest

from discovery_engine.evidence_log import (
    EVIDENCE_LOG_COLUMNS,
    append_evidence_event,
    evidence_events_to_csv,
    parse_evidence_log_csv,
    validate_evidence_event,
)


def make_event(**overrides) -> dict:
    event = {
        "event_id": "E1",
        "record_id": "R1",
        "source_url": "https://example.com/review",
        "prompt_version": "behavioral-v1",
        "model_version": "gemini-test",
        "ai_output": {"record_id": "R1", "fields": {}},
        "human_decision": "pending",
        "correction_reason": "",
        "validation_status": "passed",
        "validation_errors": [],
        "timestamp": "2026-12-25T12:00:00Z",
    }
    event.update(overrides)
    return event


class EvidenceLogTests(unittest.TestCase):
    def test_valid_event_passes_schema_and_semantic_checks(self) -> None:
        self.assertEqual(validate_evidence_event(make_event()), [])

    def test_failed_validation_requires_details_and_timezone(self) -> None:
        errors = validate_evidence_event(
            make_event(
                validation_status="failed",
                validation_errors=[],
                timestamp="2026-12-25T12:00:00",
            )
        )
        self.assertIn(
            "Failed validation requires at least one validation error.", errors
        )
        self.assertIn("timestamp must include a time zone.", errors)

    def test_corrected_or_rejected_decision_requires_reason(self) -> None:
        errors = validate_evidence_event(
            make_event(human_decision="corrected", correction_reason=" ")
        )
        self.assertIn(
            "Corrected or rejected decisions require a correction reason.", errors
        )

    def test_append_creates_new_list_without_mutating_existing_events(self) -> None:
        original = make_event()
        new_event = make_event(event_id="E2", human_decision="approved")

        result = append_evidence_event([original], new_event)

        self.assertEqual(len(result), 2)
        self.assertEqual(original["event_id"], "E1")
        self.assertEqual(new_event["event_id"], "E2")
        self.assertIsNot(result[0], original)

    def test_duplicate_event_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "already exists"):
            append_evidence_event([make_event()], make_event())

    def test_csv_export_encodes_structured_fields_as_json(self) -> None:
        csv_bytes = evidence_events_to_csv([make_event()])
        row = next(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))

        self.assertEqual(json.loads(row["ai_output"])["record_id"], "R1")
        self.assertEqual(json.loads(row["validation_errors"]), [])

    def test_csv_round_trip_preserves_event(self) -> None:
        events = [make_event()]

        parsed = parse_evidence_log_csv(evidence_events_to_csv(events))

        self.assertEqual(parsed, events)

    def test_csv_import_rejects_invalid_event_json(self) -> None:
        event = make_event()
        event["ai_output"] = json.dumps(event["ai_output"])
        event["validation_errors"] = "not-json"
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(EVIDENCE_LOG_COLUMNS)
        writer.writerow([event[column] for column in EVIDENCE_LOG_COLUMNS])

        with self.assertRaisesRegex(ValueError, "invalid JSON fields"):
            parse_evidence_log_csv(output.getvalue().encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
