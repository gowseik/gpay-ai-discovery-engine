import csv
import io
import json
from datetime import datetime


EVIDENCE_LOG_COLUMNS = [
    "event_id",
    "record_id",
    "source_url",
    "prompt_version",
    "model_version",
    "ai_output",
    "human_decision",
    "correction_reason",
    "validation_status",
    "validation_errors",
    "timestamp",
]


def validate_evidence_event(event: dict) -> list[str]:
    errors = []
    for field in EVIDENCE_LOG_COLUMNS:
        if field not in event:
            errors.append(f"Missing required field: {field}")
    if event.get("human_decision") in ("corrected", "rejected"):
        if not str(event.get("correction_reason", "")).strip():
            errors.append("Corrected or rejected decisions require a correction reason.")
    if event.get("validation_status") == "failed":
        if not event.get("validation_errors"):
            errors.append("Failed validation requires at least one validation error.")
    timestamp = event.get("timestamp")
    if isinstance(timestamp, str):
        try:
            datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if timestamp[-1:] not in ("Z",) and "+" not in timestamp and timestamp.count("-") < 3:
                errors.append("timestamp must include a time zone.")
        except ValueError:
            errors.append("timestamp must be a valid ISO 8601 date-time.")
    return errors


def append_evidence_event(events: list[dict], event: dict) -> list[dict]:
    semantic_errors = validate_evidence_event(event)
    if semantic_errors:
        raise ValueError("; ".join(semantic_errors))
    event_ids = {item["event_id"] for item in events}
    if event["event_id"] in event_ids:
        raise ValueError("event_id already exists.")
    copied_events = [dict(item) for item in events]
    return copied_events + [dict(event)]


def evidence_events_to_csv(events: list[dict]) -> bytes:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=EVIDENCE_LOG_COLUMNS)
    writer.writeheader()
    for event in events:
        row = dict(event)
        row["ai_output"] = json.dumps(row.get("ai_output"), ensure_ascii=False)
        row["validation_errors"] = json.dumps(row.get("validation_errors", []), ensure_ascii=False)
        writer.writerow({column: row.get(column, "") for column in EVIDENCE_LOG_COLUMNS})
    return output.getvalue().encode("utf-8-sig")


def parse_evidence_log_csv(content: bytes) -> list[dict]:
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != EVIDENCE_LOG_COLUMNS:
        raise ValueError("Invalid Evidence Log CSV schema.")
    events = []
    for row in reader:
        try:
            row["ai_output"] = json.loads(row["ai_output"]) if row["ai_output"] else None
            row["validation_errors"] = json.loads(row["validation_errors"])
        except json.JSONDecodeError as error:
            raise ValueError("invalid JSON fields in Evidence Log CSV.") from error
        if not isinstance(row["validation_errors"], list):
            raise ValueError("invalid JSON fields in Evidence Log CSV.")
        errors = validate_evidence_event(row)
        if errors:
            raise ValueError("; ".join(errors))
        events.append(row)
    return events
