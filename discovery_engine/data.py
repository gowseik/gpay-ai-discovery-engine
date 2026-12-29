from dataclasses import dataclass
import os
from pathlib import Path

import pandas as pd


DEFAULT_APPROVED_FILENAME = "GPay_Approved_Research_677_Corrected.csv"
DEFAULT_PENDING_FILENAME = "GPay_Human_Review_Queue-46.csv"
DEFAULT_QC_FILENAME = "GPay_QC_Exceptions_Pilot_RD042.csv"


@dataclass
class DatasetSnapshot:
    approved: pd.DataFrame
    pending: pd.DataFrame
    qc: pd.DataFrame
    eligible: pd.DataFrame
    warnings: list[str]
    errors: list[str]
    source_url_count: int
    invalid_quote_count: int


def resolve_approved_path(directory: Path) -> Path:
    configured = os.environ.get("DISCOVERY_APPROVED_FILENAME", "")
    if configured:
        filename = Path(configured)
        if filename.name != configured:
            raise ValueError("DISCOVERY_APPROVED_FILENAME must be a filename without directory components.")
        return directory / filename
    return directory / DEFAULT_APPROVED_FILENAME


def create_snapshot(
    approved: pd.DataFrame,
    pending: pd.DataFrame,
    qc: pd.DataFrame,
) -> DatasetSnapshot:
    warnings: list[str] = []
    errors: list[str] = []

    pending_ids = set(pending["record_id"].astype(str)) if "record_id" in pending else set()
    eligible_mask = pd.Series(False, index=approved.index)
    if "record_id" in approved:
        eligible_mask = ~approved["record_id"].astype(str).isin(pending_ids)
    if "human_review_status" in approved:
        eligible_mask &= approved["human_review_status"].isin(
            ["NOT_REQUIRED", "APPROVED", "CORRECTED"]
        )

    eligible = approved.loc[eligible_mask].copy()
    if len(pending):
        warnings.append("Pending records are excluded from analysis.")

    if "text" in approved and "evidence_quote" in approved:
        invalid_quotes = approved.apply(
            lambda row: bool(
                isinstance(row.get("evidence_quote"), str)
                and row["evidence_quote"]
                and isinstance(row.get("text"), str)
                and row["evidence_quote"] not in row["text"]
            ),
            axis=1,
        )
    else:
        invalid_quotes = pd.Series(False, index=approved.index)
    invalid_quote_count = int(invalid_quotes.sum())
    if invalid_quote_count:
        errors.append("AI evidence quotes are not exact substrings.")

    if "source_url" in approved:
        source_url_count = int(approved["source_url"].dropna().nunique())
        if source_url_count <= 2:
            warnings.append(
                f"The approved records reuse only {source_url_count} distinct source URLs."
            )
    else:
        source_url_count = 0

    if "processing_status" in approved:
        pending_processing = approved["processing_status"].astype(str).str.upper().eq("PENDING")
        ai_done = approved.get("ai_status", pd.Series("", index=approved.index)).astype(str).str.upper().eq("PARSED")
        qc_done = approved.get("qc_status", pd.Series("", index=approved.index)).astype(str).str.upper().eq("PASSED")
        if (pending_processing & ~(ai_done & qc_done)).any():
            warnings.append("PENDING processing_status: AI/QC outcomes do not confirm completed processing.")

    return DatasetSnapshot(
        approved=approved,
        pending=pending,
        qc=qc,
        eligible=eligible,
        warnings=warnings,
        errors=errors,
        source_url_count=source_url_count,
        invalid_quote_count=invalid_quote_count,
    )


def load_snapshot(directory: Path) -> DatasetSnapshot:
    approved = pd.read_csv(
        resolve_approved_path(directory),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    pending = pd.read_csv(
        directory / DEFAULT_PENDING_FILENAME,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    qc_path = directory / DEFAULT_QC_FILENAME
    qc = (
        pd.read_csv(qc_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if qc_path.exists()
        else pd.DataFrame()
    )
    return create_snapshot(approved, pending, qc)
