# AI-Powered Discovery Engine

This is the Python/Streamlit foundation for shared-expense discovery. Pulse shows dataset counts and relevance mix. Discover searches approved evidence, opens the original text and source reference, and marks all nine questions as not yet enriched. Decide exposes the five adjustable scoring weights, the approved core-evidence denominator, an Accuracy Check for uploaded human/AI labels, and a validated AI Evidence Log viewer. It shows no opportunity scores until human-reviewed opportunities exist. Review supports blind golden-set labeling and pending-record decisions, with separate CSV downloads; source datasets are never overwritten. The app excludes pending records from analysis and surfaces data-quality warnings.

## Run locally

From the project root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app expects the research CSVs in `Gpay NL - Grdauation Project/AI Discovery Engine Workflows and Documents`. Set `DISCOVERY_DATA_DIR` to use a different data directory.

The approved CSV defaults to `GPay_Approved_Research_677_Corrected.csv`. To use the validated provenance-documented dataset, set `DISCOVERY_APPROVED_FILENAME` to `GPay_Approved_Research_677_Provenance_Documented.csv`. The file must be present in `DISCOVERY_DATA_DIR`; it is loaded separately from `GPay_Human_Review_Queue-46.csv` and the QC exceptions file. In PowerShell, configure the current session with:

```powershell
$env:DISCOVERY_APPROVED_FILENAME = "GPay_Approved_Research_677_Provenance_Documented.csv"
streamlit run app.py
```

For this Windows development account, the same filename is also configured as a persistent user environment variable. Restart VS Code/terminals for newly started processes to inherit the updated value. To reset the default, remove the user variable or set it to an empty value.

## Validation and review

Run the focused test suite:

```powershell
python -m unittest discover -s tests -v
```

Generate the reproducible, blind 50-record reviewer template:

```powershell
python -m scripts.create_golden_set
```

The template is written to `review_outputs/golden_set_review_template.csv`. Fill the human relevance and barrier columns without adding or consulting AI predictions.

## Current implementation boundary

The behavioral extraction and AI Evidence Log JSON Schemas are in `schemas/`. Behavioral extraction v2 includes `ai_barrier_present` as an independent `yes`/`no`/`unclear` label. Yes/no require explicit source evidence and an exact excerpt; missing or ambiguous evidence is unclear, never no. This label is classified directly from source text and is not inferred from `friction_type`. `build_ai_evaluation_predictions` in `discovery_engine/evaluation.py` validates v2 extraction payloads against source text and record IDs, then flattens their barrier labels alongside existing relevance predictions into a CSV-ready frame; it never falls back to `friction_type`. Offline agreement metrics are in the same module. Request adapters are in `discovery_engine/integrations.py`; their tests use a fake HTTP transport and do not make network requests. Evidence-log append/export helpers are pure functions; no live log is written by the app.

To configure a future live run, provide `GEMINI_API_KEY`, `GEMINI_MODEL`, and `N8N_WEBHOOK_URL` through the runtime environment. `N8N_WEBHOOK_TOKEN` is optional. Never put credentials in source files or commit them. The webhook adapter expects a JSON response containing `record_id`, `processing_status` (`processing`, `completed`, or `failed`), `structured_output`, and `validation_errors`.

The supplied n8n export currently starts with a manual trigger, not an inbound Webhook node. It must be deliberately configured and tested before the dashboard can use it. The Pulse Test Engine is disabled without `N8N_WEBHOOK_URL` and requires an explicit confirmation checkbox before sending a manually entered record. No request is sent automatically or during local tests; source collection, dataset edits, and deployment are not configured.

The app warns that approved records reuse only two source URLs. Workflow `processing_status=PENDING` is not used as an approval gate: approved analysis eligibility comes from `human_review_status=NOT_REQUIRED` and membership in the approved dataset. A PENDING processing value with AI `PARSED` and QC `PASSED` outcomes is treated as a legacy/completed snapshot; a PENDING value with unsuccessful AI or QC outcomes produces a warning.
