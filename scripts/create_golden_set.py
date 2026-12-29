from pathlib import Path
import os

from discovery_engine.data import load_snapshot
from discovery_engine.golden_set import (
    GOLDEN_SET_SEED,
    GOLDEN_SET_SIZE,
    create_golden_set,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIRECTORY = (
    PROJECT_ROOT
    / "Gpay NL - Grdauation Project"
    / "AI Discovery Engine Workflows and Documents"
)
OUTPUT_PATH = PROJECT_ROOT / "review_outputs" / "golden_set_review_template.csv"


def main() -> None:
    data_directory = Path(
        os.environ.get("DISCOVERY_DATA_DIR", str(DEFAULT_DATA_DIRECTORY))
    )
    snapshot = load_snapshot(data_directory)
    if snapshot.errors:
        raise RuntimeError(
            "Cannot create a golden set from a dataset with validation errors: "
            + "; ".join(snapshot.errors)
        )

    template = create_golden_set(snapshot.eligible)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(
        f"Created {len(template)} blind-review rows at {OUTPUT_PATH} "
        f"(seed={GOLDEN_SET_SEED}; no AI prediction columns included)."
    )
    if snapshot.warnings:
        print("Dataset warnings:")
        for warning in snapshot.warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
