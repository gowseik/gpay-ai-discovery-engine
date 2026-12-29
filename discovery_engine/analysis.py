BEHAVIORAL_FIELDS = [
    "add_reason",
    "expected_next",
    "settlement_stage",
    "user_behaviour",
    "events_between",
    "time_to_settle",
    "delay_reason",
    "friction_type",
    "settlement_method",
    "after_settling",
    "payer_role",
    "self_described_role",
    "balance_trust",
    "off_app_talk",
    "group_type",
    "group_size",
    "amount",
    "unmet_need",
]


def behavioral_extraction_candidates(records):
    if "relevance_label" not in records:
        return records.iloc[0:0].copy()
    allowed = {"Direct", "Indirect", "Supporting"}
    return records.loc[records["relevance_label"].isin(allowed)].copy()


def validate_extraction_payload(payload: dict, source: dict) -> list[str]:
    errors = []
    if payload.get("schema_version") != "behavioral-extraction.v2":
        errors.append("schema_version must be behavioral-extraction.v2.")
    if payload.get("record_id") != source.get("record_id"):
        errors.append("record_id does not match the source record.")
    fields = payload.get("fields")
    if not isinstance(fields, dict):
        return errors + ["fields must be an object."]
    source_text = source.get("text", "")

    for name in BEHAVIORAL_FIELDS:
        if name not in fields:
            errors.append(f"Missing field: {name}")
            continue
        item = fields[name]
        if not isinstance(item, dict):
            errors.append(f"{name} must be an evidence object.")
            continue
        value = item.get("value")
        excerpt = item.get("evidence_excerpt")
        evidence_type = item.get("evidence_type")
        if evidence_type == "unknown" and value is not None:
            errors.append(f"{name}: unknown values must use null.")
        if evidence_type == "unknown" and excerpt is not None:
            errors.append(f"{name}: unknown values must use null.")
        if evidence_type == "explicit" and (
            not isinstance(excerpt, str) or excerpt not in source_text
        ):
            errors.append(f"{name}: evidence excerpt is not an exact source-text substring.")

    barrier = fields.get("ai_barrier_present")
    if not isinstance(barrier, dict):
        errors.append("Missing ai_barrier_present.")
    else:
        value = barrier.get("value")
        excerpt = barrier.get("evidence_excerpt")
        evidence_type = barrier.get("evidence_type")
        if value not in ("yes", "no", "unclear"):
            errors.append("ai_barrier_present has an invalid value.")
        elif value in ("yes", "no"):
            if evidence_type != "explicit":
                errors.append("Explicit yes/no barrier requires explicit evidence.")
            elif not isinstance(excerpt, str) or not excerpt or excerpt not in source_text:
                errors.append("ai_barrier_present: evidence excerpt is not an exact source-text substring.")
        elif value == "unclear":
            if excerpt is not None or evidence_type != "unknown":
                errors.append("Unclear barriers must have null evidence and unknown evidence type.")
    return errors
