import unittest

import pandas as pd

from discovery_engine.analysis import BEHAVIORAL_FIELDS
from discovery_engine.evaluation import (
    build_ai_evaluation_predictions,
    evaluate_golden_set,
    evaluate_label_set,
)


def make_extraction(record_id: str, label: str, source_text: str) -> dict:
    fields = {
        name: {
            "value": None,
            "evidence_excerpt": None,
            "evidence_type": "unknown",
        }
        for name in BEHAVIORAL_FIELDS
    }
    fields["ai_barrier_present"] = {
        "value": label,
        "evidence_excerpt": None,
        "evidence_type": "unknown",
    }
    return {
        "schema_version": "behavioral-extraction.v2",
        "record_id": record_id,
        "fields": fields,
    }


class GoldenSetEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.human = pd.DataFrame(
            {
                "record_id": ["R1", "R2", "R3", "R4", "R5"],
                "human_relevance_label": [
                    "Direct",
                    "Direct",
                    "Indirect",
                    "General",
                    "Irrelevant",
                ],
                "human_barrier_present": ["Yes", "No", "No", "Yes", "Unclear"],
            }
        )
        self.ai = pd.DataFrame(
            {
                "record_id": ["R1", "R2", "R3", "R4", "R5"],
                "ai_relevance_label": [
                    "Direct",
                    "Indirect",
                    "Indirect",
                    "General",
                    "Direct",
                ],
                "ai_barrier_present": ["Yes", "Yes", "No", "Yes", "Unclear"],
            }
        )

    def test_reports_agreement_and_barrier_target(self) -> None:
        report = evaluate_golden_set(self.human, self.ai)

        self.assertAlmostEqual(report.relevance.agreement, 0.6)
        self.assertFalse(report.relevance.meets_target)
        self.assertAlmostEqual(report.barrier.agreement, 0.8)
        self.assertTrue(report.barrier.meets_target)

    def test_reports_per_class_false_positives_and_negatives(self) -> None:
        result = evaluate_label_set(
            self.human,
            self.ai,
            name="relevance",
            human_column="human_relevance_label",
            ai_column="ai_relevance_label",
            allowed_labels=("direct", "indirect", "general", "irrelevant"),
        )
        direct = next(metric for metric in result.per_class if metric.label == "direct")

        self.assertEqual(direct.false_positive_record_ids, ("R5",))
        self.assertEqual(direct.false_negative_record_ids, ("R2",))
        self.assertEqual(int(result.confusion_matrix.to_numpy().sum()), 5)

    def test_rejects_mismatched_ids_and_missing_labels(self) -> None:
        mismatched = self.ai.iloc[:-1].copy()
        with self.assertRaisesRegex(ValueError, "record IDs do not match"):
            evaluate_golden_set(self.human, mismatched)

        blank_human = self.human.copy()
        blank_human.loc[0, "human_relevance_label"] = ""
        with self.assertRaisesRegex(ValueError, "Invalid human labels"):
            evaluate_golden_set(blank_human, self.ai)

    def test_rejects_records_outside_golden_sample(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly the golden-set"):
            evaluate_golden_set(
                self.human,
                self.ai,
                expected_record_ids=["R1", "R2", "R3", "R4", "other"],
            )

    def test_flattens_valid_barrier_extractions_for_evaluation(self) -> None:
        sources = [
            {"record_id": "R1", "text": "It was hard to collect shares."},
            {"record_id": "R2", "text": "I paid for dinner."},
        ]
        yes = make_extraction("R1", "yes", sources[0]["text"])
        yes["fields"]["ai_barrier_present"] = {
            "value": "yes",
            "evidence_excerpt": "hard to collect shares",
            "evidence_type": "explicit",
        }
        unclear = make_extraction("R2", "unclear", sources[1]["text"])
        unclear["fields"]["friction_type"] = {
            "value": "payment issue",
            "evidence_excerpt": "I paid for dinner",
            "evidence_type": "explicit",
        }
        relevance = pd.DataFrame(
            {
                "record_id": ["R1", "R2"],
                "ai_relevance_label": ["Direct", "Indirect"],
                "ai_friction_type": ["collection issue", "payment issue"],
            }
        )

        result = build_ai_evaluation_predictions(
            relevance,
            [yes, unclear],
            sources,
            expected_record_ids=["R1", "R2"],
        )

        self.assertEqual(
            list(result.columns),
            ["record_id", "ai_relevance_label", "ai_barrier_present"],
        )
        self.assertEqual(
            result["ai_barrier_present"].tolist(), ["yes", "unclear"]
        )

    def test_rejects_invalid_or_incomplete_barrier_extractions(self) -> None:
        source = {"record_id": "R1", "text": "It was hard to collect shares."}
        relevance = pd.DataFrame(
            {"record_id": ["R1"], "ai_relevance_label": ["Direct"]}
        )
        invalid = make_extraction("R1", "yes", source["text"])
        invalid["fields"]["ai_barrier_present"]["evidence_excerpt"] = None

        with self.assertRaisesRegex(ValueError, "failed validation"):
            build_ai_evaluation_predictions(relevance, [invalid], [source])

        valid = make_extraction("R1", "unclear", source["text"])
        with self.assertRaisesRegex(ValueError, "same record IDs"):
            build_ai_evaluation_predictions(relevance, [], [source])


if __name__ == "__main__":
    unittest.main()
