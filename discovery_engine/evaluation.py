from dataclasses import dataclass

import pandas as pd

from .analysis import validate_extraction_payload


@dataclass
class LabelEvaluation:
    agreement: float
    meets_target: bool
    confusion_matrix: pd.DataFrame
    per_class: list


@dataclass
class GoldenSetReport:
    relevance: LabelEvaluation
    barrier: LabelEvaluation


@dataclass
class PerClassMetric:
    label: str
    false_positive_record_ids: tuple
    false_negative_record_ids: tuple


def evaluate_label_set(
    human: pd.DataFrame,
    ai: pd.DataFrame,
    name: str,
    human_column: str,
    ai_column: str,
    allowed_labels: tuple,
    target: float = 0.80,
):
    merged = human[["record_id", human_column]].merge(
        ai[["record_id", ai_column]],
        on="record_id",
        how="inner",
        validate="one_to_one",
    )
    human_values = merged[human_column].astype(str).str.lower()
    ai_values = merged[ai_column].astype(str).str.lower()
    allowed = tuple(str(label).lower() for label in allowed_labels)
    invalid_human = set(human_values) - set(allowed)
    invalid_ai = set(ai_values) - set(allowed)
    if invalid_human or invalid_ai:
        raise ValueError("Invalid human labels or invalid AI labels.")

    labels = list(dict.fromkeys(list(allowed) + sorted(set(ai_values))))
    confusion = pd.DataFrame(
        0,
        index=labels,
        columns=labels,
        dtype=int,
    )
    for actual, predicted in zip(human_values, ai_values):
        confusion.loc[actual, predicted] += 1

    agreement = float((human_values == ai_values).mean()) if len(merged) else 0.0
    per_class = []
    for label in labels:
        fp = tuple(
            merged.loc[(human_values != label) & (ai_values == label), "record_id"].astype(str)
        )
        fn = tuple(
            merged.loc[(human_values == label) & (ai_values != label), "record_id"].astype(str)
        )
        per_class.append(PerClassMetric(label, fp, fn))

    return LabelEvaluation(
        agreement=agreement,
        meets_target=agreement >= target,
        confusion_matrix=confusion,
        per_class=per_class,
    )


def evaluate_golden_set(
    human: pd.DataFrame,
    ai: pd.DataFrame,
    expected_record_ids=None,
) -> GoldenSetReport:
    required_human = {"record_id", "human_relevance_label", "human_barrier_present"}
    required_ai = {"record_id", "ai_relevance_label", "ai_barrier_present"}
    if not required_human.issubset(human.columns) or not required_ai.issubset(ai.columns):
        raise ValueError("Missing required human or AI label columns.")

    human_ids = set(human["record_id"].astype(str))
    ai_ids = set(ai["record_id"].astype(str))
    if human_ids != ai_ids:
        raise ValueError("record IDs do not match.")
    if expected_record_ids is not None and human_ids != set(map(str, expected_record_ids)):
        raise ValueError("IDs must match exactly the golden-set.")

    relevance = evaluate_label_set(
        human,
        ai,
        "relevance",
        "human_relevance_label",
        "ai_relevance_label",
        ("Direct", "Indirect", "General", "Irrelevant", "Supporting"),
    )
    barrier = evaluate_label_set(
        human,
        ai,
        "barrier",
        "human_barrier_present",
        "ai_barrier_present",
        ("Yes", "No", "Unclear"),
    )
    return GoldenSetReport(relevance=relevance, barrier=barrier)


def build_ai_evaluation_predictions(
    relevance: pd.DataFrame,
    extractions: list[dict],
    sources: list[dict],
    expected_record_ids=None,
) -> pd.DataFrame:
    source_map = {str(source["record_id"]): source for source in sources}
    relevance_ids = list(relevance["record_id"].astype(str))
    extraction_ids = [str(item["record_id"]) for item in extractions]
    if set(relevance_ids) != set(extraction_ids):
        raise ValueError("same record IDs required for relevance and extraction.")
    if expected_record_ids is not None and set(relevance_ids) != set(map(str, expected_record_ids)):
        raise ValueError("IDs must match exactly the golden-set.")

    barrier_labels = []
    for record_id in relevance_ids:
        source = source_map.get(record_id)
        extraction = next(item for item in extractions if str(item["record_id"]) == record_id)
        if source is None:
            raise ValueError("failed validation: source record is missing.")
        errors = validate_extraction_payload(extraction, source)
        if errors:
            raise ValueError("failed validation: " + "; ".join(errors))
        barrier_labels.append(extraction["fields"]["ai_barrier_present"]["value"])

    return pd.DataFrame({
        "record_id": relevance_ids,
        "ai_relevance_label": relevance["ai_relevance_label"].astype(str).tolist(),
        "ai_barrier_present": barrier_labels,
    })
