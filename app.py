from pathlib import Path
import os
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from discovery_engine.data import load_snapshot
from discovery_engine.evidence_log import (
    evidence_events_to_csv,
    parse_evidence_log_csv,
)
from discovery_engine.integrations import (
    IntegrationError,
    N8nConfig,
    N8nWebhookAdapter,
    UrllibJsonTransport,
)
from discovery_engine.analysis import behavioral_extraction_candidates
from discovery_engine.golden_set import REVIEW_COLUMNS
from discovery_engine.review import (
    export_golden_reviews,
    export_pending_reviews,
    validate_golden_annotation,
    validate_pending_decision,
)
from discovery_engine.evaluation import evaluate_golden_set
from discovery_engine.scoring import DEFAULT_WEIGHTS


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIRECTORY = (
    PROJECT_ROOT
    / "Gpay NL - Grdauation Project"
    / "AI Discovery Engine Workflows and Documents"
)
GOLDEN_SET_PATH = (
    PROJECT_ROOT / "review_outputs" / "golden_set_review_template.csv"
)

DISCOVERY_QUESTIONS = (
    "Why is an expense added, and what is expected next?",
    "What happens between adding an expense and settling it?",
    "Why do some expenses settle in days and others in months?",
    "How do people settle, and what happens afterwards?",
    "Who pays first or settles last, and how do they describe their role?",
    "What is checked, trusted, or doubted about balances?",
    "What is discussed outside the app?",
    "How do group type, size, and amount matter?",
    "Which unmet needs recur?",
)


def _render_data_status(snapshot) -> None:
    st.info(
        "Public conversations over-represent complaints; smoothly settled "
        "expenses often leave no public trace. Counts describe this collected "
        "dataset, not all Google Pay or Indian users."
    )
    if snapshot.errors:
        st.error("Data validation needs attention.")
        for issue in snapshot.errors:
            st.write(f"- {issue}")
    else:
        st.success(
            "Dataset counts, required fields, IDs, labels, and quotes passed validation."
        )

    if snapshot.warnings:
        st.warning("Audit warnings")
        for warning in snapshot.warnings:
            st.write(f"- {warning}")


def _render_test_engine() -> None:
    st.subheader("Test Engine")
    st.caption(
        "Submit one manually entered review to the configured n8n workflow. "
        "Submission does not approve a record."
    )
    try:
        n8n_config = N8nConfig.from_environment()
        configuration_error = ""
    except (IntegrationError, ValueError) as error:
        n8n_config = None
        configuration_error = str(error)

    with st.form("test_engine_form"):
        record_id = st.text_input("Record ID")
        source_platform = st.text_input("Source platform")
        source_url = st.text_input("Source URL")
        text_type = st.selectbox(
            "Text type", ("verbatim_review", "verbatim", "paraphrased_summary")
        )
        source_text = st.text_area("Review text")
        confirm_transmission = st.checkbox(
            "I confirm this record text and source URL may be sent to n8n."
        )
        submit_test = st.form_submit_button(
            "Submit one test review", disabled=n8n_config is None
        )

    if n8n_config is None:
        st.info(f"Test submission is disabled: {configuration_error}")

    if submit_test:
        if not confirm_transmission:
            st.warning("Confirm data transmission before submitting. No request was sent.")
        elif n8n_config is None:
            st.error("n8n is not configured. No request was sent.")
        else:
            test_record = {
                "record_id": record_id,
                "source_platform": source_platform,
                "source_url": source_url,
                "text_type": text_type,
                "text": source_text,
            }
            try:
                result = N8nWebhookAdapter(
                    n8n_config, UrllibJsonTransport()
                ).submit_test_review(test_record)
            except (IntegrationError, ValueError) as error:
                st.error(f"Test workflow failed: {error}")
            else:
                st.write(f"Processing status: **{result.processing_status}**")
                if result.processing_status == "processing":
                    st.info(
                        "The workflow is still processing. This record is not approved."
                    )
                elif result.processing_status == "completed":
                    st.success(
                        "Workflow processing completed. Human review is still required."
                    )
                if result.structured_output is not None:
                    st.json(result.structured_output)
                for validation_error in result.validation_errors:
                    st.error(validation_error)


def _render_pulse(snapshot) -> None:
    st.caption("Pulse · Dataset overview")
    st.caption(
        "processing_status describes workflow phase; human_review_status "
        "describes approval eligibility. Pulse analytics use approved dataset "
        "membership and human-review eligibility, not processing_status=PENDING."
    )
    metrics = st.columns(4)
    metrics[0].metric("Total records", len(snapshot.approved) + len(snapshot.pending))
    metrics[1].metric("Approved / analysis eligible", len(snapshot.eligible))
    metrics[2].metric("Pending human review", len(snapshot.pending))
    metrics[3].metric("QC exceptions", len(snapshot.qc_exceptions))

    st.subheader("Relevance mix")
    if snapshot.relevance_counts.empty:
        st.info("No approved records are eligible for analysis.")
    else:
        relevance_table = snapshot.relevance_counts.rename("Records").rename_axis(
            "Relevance"
        )
        st.bar_chart(relevance_table)
        st.dataframe(relevance_table, use_container_width=True)
        st.caption(
            f"Denominator: {len(snapshot.eligible)} approved records. "
            "Pending records are excluded."
        )

    st.subheader("Evidence preview")
    preview_columns = [
        column
        for column in (
            "record_id",
            "source_platform",
            "relevance_label",
            "sentiment",
            "source_url",
            "text",
        )
        if column in snapshot.eligible.columns
    ]
    st.dataframe(
        snapshot.eligible[preview_columns].head(50),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Showing up to 50 approved records. Source CSVs are not modified.")
    _render_test_engine()


def _safe_http_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.netloc)
        and not parsed.username
        and not parsed.password
    )


def _render_discover(snapshot) -> None:
    st.caption("Discover · Approved evidence only")
    records = snapshot.eligible.copy()
    search_column, platform_column, relevance_column = st.columns([2, 1, 1])
    search_text = search_column.text_input("Search source text or record ID")
    platforms = sorted(records["source_platform"].dropna().astype(str).unique())
    platform_options = ["All platforms", *platforms]
    selected_platform = platform_column.selectbox(
        "Source platform", platform_options
    )
    labels = sorted(records["relevance_label"].dropna().astype(str).unique())
    relevance_options = ["All labels", *labels]
    selected_relevance = relevance_column.selectbox(
        "Relevance", relevance_options
    )

    if search_text:
        match_text = records["text"].astype(str).str.contains(
            search_text, case=False, regex=False, na=False
        )
        match_id = records["record_id"].astype(str).str.contains(
            search_text, case=False, regex=False, na=False
        )
        records = records.loc[match_text | match_id]
    if selected_platform != "All platforms":
        records = records.loc[records["source_platform"] == selected_platform]
    if selected_relevance != "All labels":
        records = records.loc[records["relevance_label"] == selected_relevance]

    st.caption(f"{len(records)} matching approved records")
    if records.empty:
        st.info("No approved records match these filters.")
    else:
        preview_columns = [
            column
            for column in (
                "record_id",
                "source_platform",
                "relevance_label",
                "sentiment",
                "published_at",
            )
            if column in records.columns
        ]
        st.dataframe(
            records[preview_columns].head(100),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Showing up to 100 results. Pending review records are excluded.")

        record_ids = records["record_id"].astype(str).tolist()
        selected_id = st.selectbox("Inspect evidence", record_ids)
        selected = records.loc[records["record_id"].astype(str) == selected_id].iloc[0]
        with st.expander(f"Evidence drawer · {selected_id}", expanded=True):
            st.write("**Original text**")
            st.text(selected["text"])
            st.write(
                f"**Source:** {selected['source_platform']} · "
                f"**Text type:** {selected['text_type']}"
            )
            if "evidence_quote" in selected.index:
                quote = str(selected["evidence_quote"]).strip()
                if quote and quote.casefold() != "unknown":
                    if quote in str(selected["text"]):
                        st.write("**Verified extracted excerpt**")
                        st.code(quote)
                    else:
                        st.warning(
                            "The stored excerpt does not exactly match source text."
                        )
            if "reasoning" in selected.index:
                reasoning = str(selected["reasoning"]).strip()
                if reasoning and reasoning.casefold() != "unknown":
                    st.write("**Existing classification rationale**")
                    st.text(reasoning)
            source_url = str(selected["source_url"]).strip()
            if _safe_http_url(source_url):
                st.link_button("Open source reference", source_url)
            else:
                st.warning("The source reference is not a valid HTTP(S) URL.")

    st.subheader("Nine-question research board")
    st.caption(
        "Second-pass behavioral extraction has not run. These are explicit "
        "evidence gaps, not findings about user behavior."
    )
    cards = st.columns(3)
    for index, question in enumerate(DISCOVERY_QUESTIONS):
        with cards[index % len(cards)]:
            st.markdown(f"**{index + 1}. {question}**")
            st.info("Not yet enriched: no second-pass extraction is available.")

    _render_test_engine()


def _render_golden_set_review(snapshot) -> None:
    if not GOLDEN_SET_PATH.is_file():
        st.error(
            "Golden-set template is missing. Run "
            "`python -m scripts.create_golden_set` before labeling."
        )
        return
    try:
        template = pd.read_csv(
            GOLDEN_SET_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"Could not load the golden-set template: {error}")
        return

    if tuple(template.columns) != REVIEW_COLUMNS or len(template) != 50:
        st.error("Golden-set template has an unexpected schema or record count.")
        return
    eligible_ids = set(snapshot.eligible["record_id"].astype(str))
    if not set(template["record_id"].astype(str)).issubset(eligible_ids):
        st.error("Golden-set template contains records outside the approved dataset.")
        return

    st.caption(
        "AI labels and predictions are hidden here. Label records independently; "
        "the source text and template remain unchanged."
    )
    annotations = st.session_state.setdefault("golden_review_annotations", {})
    st.metric("Golden records labeled", f"{len(annotations)} / {len(template)}")
    selected_id = st.selectbox(
        "Golden-set record",
        template["record_id"].astype(str).tolist(),
        key="golden_record_id",
    )
    selected = template.loc[template["record_id"] == selected_id].iloc[0]
    with st.expander(f"Original evidence · {selected_id}", expanded=True):
        st.write(
            f"**Source:** {selected['source_platform']} · "
            f"**Text type:** {selected['text_type']}"
        )
        st.text(selected["text"])
        if _safe_http_url(str(selected["source_url"])):
            st.link_button("Open source reference", str(selected["source_url"]))
        else:
            st.warning("The source reference is not a valid HTTP(S) URL.")

    saved = annotations.get(selected_id, {})
    relevance_options = [
        "",
        "Direct",
        "Indirect",
        "General",
        "Irrelevant",
        "Supporting",
    ]
    barrier_options = ["", "Yes", "No", "Unclear"]
    with st.form("golden_label_form"):
        human_relevance = st.selectbox(
            "Human relevance label",
            relevance_options,
            index=(
                relevance_options.index(saved["human_relevance_label"])
                if saved.get("human_relevance_label") in relevance_options
                else 0
            ),
        )
        human_barrier = st.selectbox(
            "Barrier present",
            barrier_options,
            index=(
                barrier_options.index(saved["human_barrier_present"])
                if saved.get("human_barrier_present") in barrier_options
                else 0
            ),
        )
        barrier_excerpt = st.text_input(
            "Exact barrier excerpt (required when Yes)",
            value=saved.get("human_barrier_excerpt", ""),
        )
        reviewer_notes = st.text_area(
            "Reviewer notes", value=saved.get("reviewer_notes", "")
        )
        save_annotation = st.form_submit_button("Save human labels")

    if save_annotation:
        annotation = {
            "human_relevance_label": human_relevance,
            "human_barrier_present": human_barrier,
            "human_barrier_excerpt": barrier_excerpt,
            "reviewer_notes": reviewer_notes,
        }
        errors = validate_golden_annotation(str(selected["text"]), annotation)
        if errors:
            for error in errors:
                st.error(error)
        else:
            annotations[selected_id] = annotation
            st.success("Human labels saved in this session.")

    try:
        export = export_golden_reviews(template, annotations)
    except ValueError as error:
        st.error(f"Cannot export golden-set labels: {error}")
    else:
        st.download_button(
            "Download golden-set annotations",
            data=export.to_csv(index=False).encode("utf-8-sig"),
            file_name="golden_set_human_labels.csv",
            mime="text/csv",
            key="download_golden_annotations",
        )


def _render_pending_queue_review(snapshot) -> None:
    queue = snapshot.pending
    st.caption(
        "These records are paraphrased summaries. Verify the original source "
        "before approving or correcting; never treat the summary as a verbatim quote."
    )
    if queue.empty:
        st.info("There are no pending records to review.")
        return

    decisions = st.session_state.setdefault("pending_review_decisions", {})
    st.metric("Pending records reviewed", f"{len(decisions)} / {len(queue)}")
    selected_id = st.selectbox(
        "Pending record",
        queue["record_id"].astype(str).tolist(),
        key="pending_record_id",
    )
    selected = queue.loc[queue["record_id"].astype(str) == selected_id].iloc[0]
    source_url = str(selected["source_url"])
    with st.expander(f"Pending evidence · {selected_id}", expanded=True):
        st.write(
            f"**Source:** {selected['source_platform']} · "
            f"**Text type:** {selected['text_type']}"
        )
        st.write(f"**Current AI relevance label:** {selected['relevance_label']}")
        st.text(selected["text"])
        if _safe_http_url(source_url):
            st.link_button("Verify original source", source_url)
        else:
            st.warning("The source reference is not a valid HTTP(S) URL.")

    saved = decisions.get(selected_id, {})
    review_options = [
        "",
        "Approve current label",
        "Correct current label",
        "Reject record",
    ]
    relevance_options = [
        "",
        "Direct",
        "Indirect",
        "General",
        "Irrelevant",
        "Supporting",
    ]
    with st.form("pending_review_form"):
        review_decision = st.selectbox(
            "Review decision",
            review_options,
            index=(
                review_options.index(saved["review_decision"])
                if saved.get("review_decision") in review_options
                else 0
            ),
        )
        corrected_label = st.selectbox(
            "Corrected relevance label",
            relevance_options,
            index=(
                relevance_options.index(saved["human_relevance_label"])
                if saved.get("human_relevance_label") in relevance_options
                else 0
            ),
        )
        reviewer = st.text_input("Reviewer name", value=saved.get("reviewer", ""))
        reason = st.text_area("Review reason", value=saved.get("review_reason", ""))
        source_verified = st.checkbox(
            "I verified this paraphrased summary against the original source.",
            value=saved.get("source_verified", False),
        )
        save_decision = st.form_submit_button("Save review decision")

    if save_decision:
        decision = {
            "review_decision": review_decision,
            "human_relevance_label": corrected_label,
            "reviewer": reviewer,
            "review_reason": reason,
            "source_verified": source_verified,
        }
        errors = validate_pending_decision(
            str(selected["relevance_label"]),
            review_decision,
            corrected_label,
            reviewer,
            reason,
            source_verified,
        )
        if errors:
            for error in errors:
                st.error(error)
        else:
            decisions[selected_id] = decision
            st.success("Review decision saved in this session.")

    try:
        export = export_pending_reviews(queue, decisions)
    except ValueError as error:
        st.error(f"Cannot export pending review decisions: {error}")
    else:
        st.download_button(
            "Download pending review decisions",
            data=export.to_csv(index=False).encode("utf-8-sig"),
            file_name="human_review_decisions.csv",
            mime="text/csv",
            key="download_pending_decisions",
        )


def _render_review(snapshot) -> None:
    st.caption("Review · Human decisions are exported separately")
    golden_tab, pending_tab = st.tabs(
        ["Golden-set labels", "Pending records"]
    )
    with golden_tab:
        _render_golden_set_review(snapshot)
    with pending_tab:
        _render_pending_queue_review(snapshot)
    _render_test_engine()


def _render_decide(snapshot) -> None:
    st.caption("Decide · Transparent opportunity prioritization")
    core_count = len(behavioral_extraction_candidates(snapshot.eligible))
    st.metric("Approved core-evidence denominator", core_count)
    st.caption(
        "Reach counts use approved Direct, Indirect, and Supporting records. "
        "Pending records are excluded; these counts describe this dataset only."
    )
    st.write(
        "Weighted score = Σ (factor score ÷ 5 × factor weight). "
        "This is a prioritization aid, not a probability of impact."
    )

    st.subheader("Adjust scoring weights")
    factor_names = tuple(DEFAULT_WEIGHTS)
    weight_columns = st.columns(len(factor_names))
    weights = {}
    for column, factor in zip(weight_columns, factor_names):
        with column:
            weights[factor] = st.number_input(
                factor.replace("_", " ").title(),
                min_value=0,
                max_value=100,
                value=int(DEFAULT_WEIGHTS[factor]),
                step=5,
                key=f"weight_{factor}",
            )
    weight_total = sum(weights.values())
    if weight_total == 100:
        st.success("Weights total 100%.")
    else:
        st.warning(f"Weights total {weight_total}%; adjust them to total 100%.")

    st.subheader("Opportunity comparison")
    st.info(
        "No human-reviewed opportunities are available yet. Scores and rankings "
        "will appear only after evidence-backed opportunities, component scores, "
        "and required owner/rationale are supplied."
    )
    st.caption(
        "Business-metric link and confidence-after-validation are judgment-based "
        "factors and require an owner and written rationale."
    )
    _render_accuracy_check()
    _render_evidence_log()
    _render_test_engine()


def _render_accuracy_check() -> None:
    st.subheader("Golden-set accuracy check")
    st.caption(
        "Import labels completed without AI predictions and matching AI outputs. "
        "Required AI columns: record_id, ai_relevance_label, ai_barrier_present."
    )
    human_file = st.file_uploader(
        "Completed human-label CSV",
        type=["csv"],
        key="accuracy_human_labels",
    )
    ai_file = st.file_uploader(
        "AI-prediction CSV",
        type=["csv"],
        key="accuracy_ai_predictions",
    )
    if human_file is None or ai_file is None:
        st.info("Upload both completed files to calculate agreement.")
        return
    if not GOLDEN_SET_PATH.is_file():
        st.error("The golden-set template is missing; expected IDs cannot be checked.")
        return

    try:
        golden_template = pd.read_csv(
            GOLDEN_SET_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
        human_labels = pd.read_csv(
            human_file, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
        ai_labels = pd.read_csv(
            ai_file, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
        report = evaluate_golden_set(
            human_labels,
            ai_labels,
            expected_record_ids=golden_template["record_id"].astype(str).tolist(),
        )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        st.error(f"Could not evaluate the uploaded files: {error}")
        return

    result_columns = st.columns(2)
    for column, result in zip(result_columns, (report.relevance, report.barrier)):
        with column:
            st.markdown(f"**{result.name.title()} classification**")
            st.metric("Agreement", f"{result.agreement:.0%}")
            st.caption(
                f"{result.sample_size} records · target "
                f"{result.acceptance_target:.0%} · "
                f"{'meets target' if result.meets_target else 'below target'}"
            )
            if not result.meets_target:
                st.warning("Below target; review disagreements before further runs.")
            st.dataframe(result.confusion_matrix, use_container_width=True)
            class_rows = [
                {
                    "label": metric.label,
                    "support": metric.support,
                    "precision": metric.precision,
                    "recall": metric.recall,
                    "false positives": ", ".join(
                        metric.false_positive_record_ids
                    ),
                    "false negatives": ", ".join(
                        metric.false_negative_record_ids
                    ),
                }
                for metric in result.per_class
            ]
            st.dataframe(
                pd.DataFrame(class_rows), use_container_width=True, hide_index=True
            )


def _render_evidence_log() -> None:
    st.subheader("AI Evidence Log")
    st.caption(
        "Import a validated log CSV to inspect processing, validation, and human "
        "decisions. The app does not create or persist log events."
    )
    uploaded_log = st.file_uploader(
        "Evidence Log CSV",
        type=["csv"],
        key="evidence_log_upload",
    )
    if uploaded_log is None:
        st.info("No AI Evidence Log events have been generated yet.")
        return

    try:
        events = parse_evidence_log_csv(uploaded_log.getvalue())
    except ValueError as error:
        st.error(f"Could not load the Evidence Log: {error}")
        return
    if not events:
        st.info("The imported Evidence Log contains no events.")
        return

    overview = pd.DataFrame(
        [
            {
                "event_id": event["event_id"],
                "record_id": event["record_id"],
                "source_url": event["source_url"],
                "prompt_version": event["prompt_version"],
                "model_version": event["model_version"],
                "human_decision": event["human_decision"],
                "validation_status": event["validation_status"],
                "timestamp": event["timestamp"],
            }
            for event in events
        ]
    )
    st.dataframe(overview, use_container_width=True, hide_index=True)
    selected_event_id = st.selectbox(
        "Inspect log event",
        [event["event_id"] for event in events],
        key="evidence_log_event",
    )
    event = next(
        item for item in events if item["event_id"] == selected_event_id
    )
    st.write(f"**Human decision:** {event['human_decision']}")
    st.write(f"**Validation:** {event['validation_status']}")
    if event["ai_output"] is not None:
        st.write("**Original AI output**")
        st.json(event["ai_output"])
    if event["correction_reason"]:
        st.write("**Correction/rejection reason**")
        st.text(event["correction_reason"])
    for validation_error in event["validation_errors"]:
        st.error(validation_error)

    st.download_button(
        "Download validated Evidence Log",
        data=evidence_events_to_csv(events),
        file_name="ai_evidence_log.csv",
        mime="text/csv",
        key="download_evidence_log",
    )


def main() -> None:
    st.set_page_config(
        page_title="AI Discovery Engine",
        page_icon="🔎",
        layout="wide",
    )
    st.title("AI-Powered Discovery Engine")
    st.caption("Shared-expense research intelligence")

    data_directory = Path(
        os.environ.get("DISCOVERY_DATA_DIR", str(DEFAULT_DATA_DIRECTORY))
    )
    try:
        snapshot = load_snapshot(data_directory)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"Could not load the research datasets: {error}")
        st.stop()

    _render_data_status(snapshot)
    if snapshot.errors:
        st.info("Pulse and Discover require a reconciled, valid research dataset.")
        return
    screen = st.radio(
        "Discovery screen",
        ("Pulse", "Discover", "Decide", "Review"),
        horizontal=True,
        label_visibility="collapsed",
    )
    if screen == "Pulse":
        _render_pulse(snapshot)
    elif screen == "Discover":
        _render_discover(snapshot)
    elif screen == "Decide":
        _render_decide(snapshot)
    else:
        _render_review(snapshot)


if __name__ == "__main__":
    main()
