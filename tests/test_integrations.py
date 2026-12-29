import json
import unittest
from collections.abc import Mapping

from discovery_engine.analysis import BEHAVIORAL_FIELDS
from discovery_engine.integrations import (
    GeminiAdapter,
    GeminiConfig,
    HttpResponse,
    IntegrationError,
    N8nConfig,
    N8nWebhookAdapter,
)


class FakeTransport:
    def __init__(self, response: object, status_code: int = 200) -> None:
        self.response = response
        self.status_code = status_code
        self.calls: list[tuple[str, Mapping[str, str], dict]] = []

    def post(self, url, headers, body, timeout_seconds) -> HttpResponse:
        self.calls.append(
            (url, dict(headers), json.loads(body.decode("utf-8")))
        )
        response_body = (
            self.response
            if isinstance(self.response, bytes)
            else json.dumps(self.response).encode("utf-8")
        )
        return HttpResponse(self.status_code, response_body)


def make_extraction(record_id: str, source_text: str) -> dict:
    fields = {
        name: {
            "value": None,
            "evidence_excerpt": None,
            "evidence_type": "unknown",
        }
        for name in BEHAVIORAL_FIELDS
    }
    fields["ai_barrier_present"] = {
        "value": "unclear",
        "evidence_excerpt": None,
        "evidence_type": "unknown",
    }
    fields["user_behaviour"] = {
        "value": "split dinner costs",
        "evidence_excerpt": source_text,
        "evidence_type": "explicit",
    }
    return {
        "schema_version": "behavioral-extraction.v2",
        "record_id": record_id,
        "fields": fields,
    }


class IntegrationAdapterTests(unittest.TestCase):
    def test_gemini_request_uses_header_auth_and_validates_response(self) -> None:
        source = {
            "record_id": "R1",
            "text_type": "verbatim_review",
            "text": "We split the dinner bill.",
        }
        extraction = make_extraction("R1", source["text"])
        transport = FakeTransport(
            {"candidates": [{"content": {"parts": [{"text": json.dumps(extraction)}]}}]}
        )
        adapter = GeminiAdapter(
            GeminiConfig(api_key="test-secret", model="gemini-test"),
            transport,
        )

        result = adapter.extract(source)

        self.assertEqual(result, extraction)
        url, headers, request_payload = transport.calls[0]
        self.assertNotIn("test-secret", url)
        self.assertEqual(headers["X-Goog-Api-Key"], "test-secret")
        self.assertEqual(
            request_payload["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertIn("responseSchema", request_payload["generationConfig"])
        barrier_schema = request_payload["generationConfig"]["responseSchema"][
            "properties"
        ]["fields"]["properties"]["ai_barrier_present"]
        self.assertEqual(
            barrier_schema["properties"]["value"]["enum"],
            ["yes", "no", "unclear"],
        )
        system_prompt = request_payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("Never derive this label from friction_type", system_prompt)
        self.assertIn("Silence is unclear, not no", system_prompt)

    def test_gemini_rejects_non_exact_evidence(self) -> None:
        source = {
            "record_id": "R1",
            "text_type": "verbatim_review",
            "text": "We split the dinner bill.",
        }
        extraction = make_extraction("R1", source["text"])
        extraction["fields"]["user_behaviour"]["evidence_excerpt"] = "split dinner"
        adapter = GeminiAdapter(
            GeminiConfig(api_key="test-secret", model="gemini-test"),
            FakeTransport(
                {"candidates": [{"content": {"parts": [{"text": json.dumps(extraction)}]}}]}
            ),
        )

        with self.assertRaisesRegex(IntegrationError, "failed validation"):
            adapter.extract(source)

    def test_n8n_processing_result_is_not_reported_as_approved(self) -> None:
        record = {
            "record_id": "R1",
            "source_platform": "Reddit",
            "source_url": "https://example.com/post",
            "text_type": "verbatim",
            "text": "We split the dinner bill.",
        }
        transport = FakeTransport(
            {
                "record_id": "R1",
                "processing_status": "processing",
                "structured_output": None,
                "validation_errors": [],
            }
        )
        adapter = N8nWebhookAdapter(
            N8nConfig("https://example.com/webhook", "test-token"),
            transport,
        )

        result = adapter.submit_test_review(record)

        self.assertEqual(result.processing_status, "processing")
        self.assertIsNone(result.structured_output)
        self.assertEqual(
            transport.calls[0][1]["X-N8N-Webhook-Token"], "test-token"
        )

    def test_n8n_rejects_completed_result_without_output(self) -> None:
        record = {
            "record_id": "R1",
            "source_platform": "Reddit",
            "source_url": "https://example.com/post",
            "text_type": "verbatim",
            "text": "We split the dinner bill.",
        }
        adapter = N8nWebhookAdapter(
            N8nConfig("https://example.com/webhook"),
            FakeTransport(
                {
                    "record_id": "R1",
                    "processing_status": "completed",
                    "structured_output": None,
                    "validation_errors": [],
                }
            ),
        )

        with self.assertRaisesRegex(
            IntegrationError, "without structured_output"
        ):
            adapter.submit_test_review(record)

    def test_n8n_rejects_approval_as_processing_status(self) -> None:
        record = {
            "record_id": "R1",
            "source_platform": "Reddit",
            "source_url": "https://example.com/post",
            "text_type": "verbatim",
            "text": "We split the dinner bill.",
        }
        adapter = N8nWebhookAdapter(
            N8nConfig("https://example.com/webhook"),
            FakeTransport(
                {
                    "record_id": "R1",
                    "processing_status": "approved",
                    "structured_output": {},
                    "validation_errors": [],
                }
            ),
        )

        with self.assertRaisesRegex(
            IntegrationError, "unsupported processing_status"
        ):
            adapter.submit_test_review(record)

    def test_n8n_rejects_malformed_status_without_type_error(self) -> None:
        record = {
            "record_id": "R1",
            "source_platform": "Reddit",
            "source_url": "https://example.com/post",
            "text_type": "verbatim",
            "text": "We split the dinner bill.",
        }
        adapter = N8nWebhookAdapter(
            N8nConfig("https://example.com/webhook"),
            FakeTransport(
                {
                    "record_id": "R1",
                    "processing_status": [],
                    "structured_output": {},
                    "validation_errors": [],
                }
            ),
        )

        with self.assertRaisesRegex(
            IntegrationError, "unsupported processing_status"
        ):
            adapter.submit_test_review(record)

    def test_adapters_reject_non_string_required_record_fields(self) -> None:
        adapter = GeminiAdapter(
            GeminiConfig(api_key="test-secret", model="gemini-test"),
            FakeTransport({}),
        )

        with self.assertRaisesRegex(ValueError, "record_id"):
            adapter.extract(
                {
                    "record_id": None,
                    "text_type": "verbatim",
                    "text": "We split the dinner bill.",
                }
            )

    def test_n8n_config_rejects_embedded_credentials(self) -> None:
        with self.assertRaisesRegex(ValueError, "without embedded credentials"):
            N8nConfig("https://user:secret@example.com/webhook")


if __name__ == "__main__":
    unittest.main()
