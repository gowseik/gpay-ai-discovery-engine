# 20-Record Human Annotation Golden Set - Selection Methodology

## Purpose
Select 20 records for independent human annotation of Google Pay shared-expense intelligence. This exercise is isolated from the existing implementation and frozen 50-record golden set.

## Date requirement
- Every selected review was published from 29 September 2026 through 29 December 2026.
- The three-month window is inclusive.

## Read-only inputs reviewed
- Approved 677-record dataset: `GPay_Approved_Research_677_Provenance_Documented.csv`
- Existing annotation guidance: `review_outputs/golden_set_annotation_instructions.txt`
- Existing relevance labels: Direct, Indirect, General, Irrelevant, Supporting
- Existing barrier labels: Yes, No, Unclear
- Existing friction categories observed in the project: amount disagreement, coordination, discoverability, forgetfulness, ledger reconciliation, payment friction, social friction, trust, unknown

## Selection method
- Selected 20 unique approved record IDs published inside the date window.
- Used only record text and source metadata for manual candidate selection.
- Did not use AI relevance labels, AI predictions, AI evidence, sentiment, reasoning, or existing project classifications.
- Excluded every ID in the frozen 50-record golden set.
- Used content-oriented themes to improve coverage: shared-expense or split experiences, payment or reconciliation experiences, feature suggestions, unrelated app or payment issues, and supporting contextual experience.
- Included one Apple App Store record and 19 Google Play records.

## Coverage intent
- Shared-expense, split, or settlement context: 8 records
- Indirect payment or reconciliation context: 4 records
- Shared-expense feature or opinion context: 4 records
- Unrelated app/payment context: 3 records
- Supporting contextual experience: 1 record

This is selection intent, not a human-labelled relevance distribution. The human relevance and barrier fields remain blank and must be completed independently.

## Required human annotation labels
- Relevance: Direct, Indirect, General, Irrelevant, Supporting
- Barrier presence: Yes, No, Unclear
- Friction type: use the existing project friction categories listed above, or leave blank when no friction is stated.

No AI evaluation or agreement calculation is performed for this exercise.
