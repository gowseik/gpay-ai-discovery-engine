import pandas as pd


GOLDEN_SET_SIZE = 50
GOLDEN_SET_SEED = 20261225
REVIEW_COLUMNS = [
    "record_id",
    "source_platform",
    "published_at",
    "source_url",
    "text_type",
    "text",
    "human_relevance_label",
    "human_barrier_present",
    "human_barrier_excerpt",
    "reviewer_notes",
]


def create_golden_set(
    records: pd.DataFrame,
    sample_size: int = GOLDEN_SET_SIZE,
    seed: int = GOLDEN_SET_SEED,
) -> pd.DataFrame:
    required = {"record_id", "source_platform", "published_at", "source_url", "text_type", "text", "relevance_label"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    allowed = {"Direct", "Indirect", "General", "Irrelevant", "Supporting"}
    unknown = set(records["relevance_label"].dropna().unique()) - allowed
    if unknown:
        raise ValueError("unrecognized relevance labels: " + ", ".join(sorted(unknown)))

    labels = [label for label in ["Direct", "Indirect", "General", "Irrelevant", "Supporting"]]
    available = records["relevance_label"].unique()
    labels = [label for label in labels if label in available]
    allocation = [max(1, sample_size // len(labels)) for _ in labels]
    remaining = sample_size - sum(allocation)
    for index in range(remaining):
        allocation[index % len(allocation)] += 1

    frames = []
    for label, count in zip(labels, allocation):
        stratum = records.loc[records["relevance_label"] == label]
        count = min(count, len(stratum))
        frames.append(stratum.sample(n=count, random_state=seed))

    selected = pd.concat(frames).sample(frac=1, random_state=seed)
    output = selected[
        ["record_id", "source_platform", "published_at", "source_url", "text_type", "text"]
    ].copy()
    output["human_relevance_label"] = ""
    output["human_barrier_present"] = ""
    output["human_barrier_excerpt"] = ""
    output["reviewer_notes"] = ""
    return output.reset_index(drop=True)
