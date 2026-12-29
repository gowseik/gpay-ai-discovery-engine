import json
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .analysis import validate_extraction_payload


class IntegrationError(RuntimeError):
    pass


class HttpResponse:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.body = body


class UrllibJsonTransport:
    def post(self, url, headers, body, timeout_seconds):
        request = Request(url, data=body, headers=headers, method="POST")
        with urlopen(request, timeout=timeout_seconds) as response:
            return HttpResponse(response.status, response.read())


@dataclass
class GeminiConfig:
    api_key: str
    model: str


@dataclass
class N8nConfig:
    webhook_url: str
    token: str | None = None

    def __post_init__(self) -> None:
        parsed = urlsplit(self.webhook_url)
        if parsed.username or parsed.password:
            raise ValueError("N8N webhook URL must be provided without embedded credentials.")


@dataclass
class N8nResult:
    record_id: str
    processing_status: str
    structured_output: dict | None
    validation_errors: list[str]


class GeminiAdapter:
    def __init__(self, config: GeminiConfig, transport) -> None:
        self.config = config
        self.transport = transport

    def extract(self, source: Mapping) -> dict:
        for field in ("record_id", "text", "text_type"):
            if not isinstance(source.get(field), str) or not source[field]:
                raise ValueError(f"{field} must be a nonblank string.")
        system_prompt = (
            "Never derive this label from friction_type. "
            "Silence is unclear, not no. Use explicit exact source evidence for yes/no."
        )
        response_schema = {
            "type": "object",
            "properties": {
                "schema_version": {"type": "string"},
                "record_id": {"type": "string"},
                "fields": {
                    "type": "object",
                    "properties": {
                        "ai_barrier_present": {
                            "type": "object",
                            "properties": {
                                "value": {"type": "string", "enum": ["yes", "no", "unclear"]}
                            },
                        }
                    },
                },
            },
        }
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": json.dumps(dict(source))}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.model}:generateContent"
        response = self.transport.post(
            url,
            {"X-Goog-Api-Key": self.config.api_key, "Content-Type": "application/json"},
            json.dumps(body).encode("utf-8"),
            30,
        )
        try:
            payload = json.loads(response.body)
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            extraction = json.loads(text)
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            raise IntegrationError("Gemini returned a malformed extraction.") from error
        errors = validate_extraction_payload(extraction, dict(source))
        if errors:
            raise IntegrationError("Gemini extraction failed validation: " + "; ".join(errors))
        return extraction


class N8nWebhookAdapter:
    def __init__(self, config: N8nConfig, transport) -> None:
        self.config = config
        self.transport = transport

    def submit_test_review(self, record: Mapping) -> N8nResult:
        for field in ("record_id", "source_platform", "source_url", "text_type", "text"):
            if not isinstance(record.get(field), str) or not record[field]:
                raise ValueError(f"{field} must be a nonblank string.")
        headers = {"Content-Type": "application/json"}
        if self.config.token:
            headers["X-N8N-Webhook-Token"] = self.config.token
        response = self.transport.post(
            self.config.webhook_url,
            headers,
            json.dumps(dict(record)).encode("utf-8"),
            30,
        )
        try:
            payload = json.loads(response.body)
            status = payload["processing_status"]
            record_id = payload["record_id"]
            structured_output = payload.get("structured_output")
            validation_errors = payload.get("validation_errors", [])
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise IntegrationError("Malformed n8n response.") from error
        if not isinstance(status, str) or status not in ("processing", "completed", "failed"):
            raise IntegrationError("n8n response has unsupported processing_status.")
        if record_id != record["record_id"]:
            raise IntegrationError("n8n response record_id does not match the submitted record.")
        if status == "completed" and structured_output is None:
            raise IntegrationError("n8n completed response without structured_output.")
        if not isinstance(validation_errors, list):
            raise IntegrationError("n8n validation_errors must be a list.")
        return N8nResult(record_id, status, structured_output, validation_errors)
