import pandas as pd


RELEVANCE_LABELS = ("Direct", "Indirect", "General", "Irrelevant", "Supporting")


def validate_golden_annotation(source_text: str, annotation: dict) -> list[str]:
    errors = []
    if annotation.get("human_relevance_label") not in RELEVANCE_LABELS:
        errors.append("Human relevance label is invalid.")
    barrier = annotation.get("human_barrier_present")
    if barrier not in ("Yes", "No", "Unclear"):
        errors.append("Human barrier presence label is invalid.")
    if barrier == "Yes":
        excerpt = annotation.get("human_barrier_excerpt", "")
        if not excerpt:
            errors.append("Barrier evidence excerpt is required.")
        elif isinstance(source_text, str) and excerpt not in source_text:
            errors.append("Barrier evidence excerpt must exactly match the source text.")
    elif barrier in ("No", "Unclear") and annotation.get("human_barrier_excerpt"):
        errors.append("Barrier excerpt must be blank for No or Unclear.")
    return errors


def export_golden_reviews(template: pd.DataFrame, annotations: dict) -> pd.DataFrame:
    output = template.copy(deep=True)
    for record_id, annotation in annotations.items():
        mask = output["record_id"].astype(str) == str(record_id)
        for column in (
            "human_relevance_label",
            "human_barrier_present",
            "human_barrier_excerpt",
            "reviewer_notes",
        ):
            if column in annotation:
                output.loc[mask, column] = annotation[column]
    return output


def validate_pending_decision(
    relevance_label: str,
    decision: str,
    reviewer: str,
    reason: str,
    correction_reason: str,
    source_verified: bool,
) -> list[str]:
    errors = []
    if not reviewer or not str(reviewer).strip():
        errors.append("Reviewer name is required.")
    if not reason or not str(reason).strip():
        errors.append("Review reason is required.")
    if not source_verified:
        errors.append("Verify the original source before approval or correction.")
    if decision not in ("Approve current label", "Correct current label", "Reject record"):
        errors.append("Invalid review decision.")
    if decision == "Correct current label" and relevance_label not in RELEVANCE_LABELS:
        errors.append("Human relevance label is invalid.")
    return errors


def export_pending_reviews(queue: pd.DataFrame, decisions: dict) -> pd.DataFrame:
    output = queue.copy(deep=True)
    output["review_decision"] = ""
    output["reviewer"] = ""
    output["review_reason"] = ""
    output["source_verified"] = "false"
    for record_id, decision in decisions.items():
        mask = output["record_id"].astype(str) == str(record_id)
        decision_name = str(decision.get("review_decision", ""))
        normalized = {
            "Approve current label": "APPROVED",
            "Correct current label": "CORRECTED",
            "Reject record": "REJECTED",
        }.get(decision_name, decision_name.upper())
        output.loc[mask, "review_decision"] = normalized
        output.loc[mask, "reviewer"] = decision.get("reviewer", "")
        output.loc[mask, "review_reason"] = decision.get("review_reason", "")
        output.loc[mask, "source_verified"] = (
            "true" if decision.get("source_verified") else "false"
        )
        if "human_relevance_label" in decision:
            output.loc[mask, "human_relevance_label"] = decision["human_relevance_label"]
    return output
