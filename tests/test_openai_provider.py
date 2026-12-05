import http.client
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.cli import main
from src.dataset import Pair
from src.experiment import run_experiment
from src.openai_provider import OpenAIProvider
from src.provider import ProviderError
from src.schema import read_json


FIXTURE_KEY = "fixture-token-for-mocked-http"
FIXTURE_PROMPT = "Synthetic prompt for testing only."
FIXTURE_ANSWER = json.dumps({
    "conflicting_claim": "The synthetic claims differ.",
    "conflict_type": "contradictory_results",
    "explanation": "The first fixture says yes. The second fixture says no.",
})
FIXTURE_USAGE = {"input_tokens": 19, "output_tokens": 33, "total_tokens": 52}


def response_body(text: str = FIXTURE_ANSWER, status: str = "completed") -> bytes:
    return json.dumps({
        "id": "resp_fixture",
        "model": "fixture-returned-model",
        "status": status,
        "usage": FIXTURE_USAGE,
        "service_tier": "default",
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": text, "annotations": []},
            ]},
        ],
    }).encode("utf-8")


class OpenAIProviderTests(unittest.TestCase):
    def setUp(self):
        key = patch.dict(os.environ, {"OPENAI_API_KEY": FIXTURE_KEY})
        https = patch("src.http_json.http.client.HTTPSConnection")
        key.start()
        self.addCleanup(key.stop)
        self.https = https.start()
        self.addCleanup(https.stop)
        self.connection = self.https.return_value
        self.http_response = self.connection.getresponse.return_value
        self.http_response.status = 200
        self.http_response.getheader.return_value = "req_fixture"
        self.provider = OpenAIProvider()

    def test_independent_request_settings_and_usage(self):
        body = response_body()
        self.http_response.read.return_value = body
        for prompt in (FIXTURE_PROMPT, "Another synthetic prompt."):
            result = self.provider.complete(prompt)
            self.assertEqual(result.text, FIXTURE_ANSWER)
            self.assertEqual(result.response_body, body)
            self.assertEqual(result.metadata["model"], "fixture-returned-model")
            self.assertEqual(result.metadata["request_id"], "req_fixture")
            self.assertEqual(result.metadata["usage"], FIXTURE_USAGE)
            args, kwargs = self.connection.request.call_args
            self.assertEqual(args, ("POST", "/v1/responses"))
            self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {FIXTURE_KEY}")
            self.assertEqual(json.loads(kwargs["body"]), {
                "model": "gpt-6-luna", "input": prompt, "service_tier": "default",
                "max_output_tokens": 500, "tools": [], "reasoning": {"effort": "none"},
                "store": False,
            })
        self.assertEqual(self.connection.request.call_count, 2)

    def test_model_check_only_sends_get_without_body(self):
        self.http_response.read.return_value = b'{"id":"gpt-6-luna","object":"model"}'
        self.provider.check_access()
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("GET", "/v1/models/gpt-6-luna"))
        self.assertIsNone(kwargs["body"])
        self.connection.request.assert_called_once()

    def test_http_error_is_preserved_and_key_is_redacted(self):
        self.http_response.status = 401
        self.http_response.read.return_value = json.dumps({"error": FIXTURE_KEY}).encode("utf-8")
        with self.assertRaisesRegex(ProviderError, "HTTP 401") as context:
            self.provider.complete(FIXTURE_PROMPT)
        self.assertEqual(context.exception.response_body, b'{"error": "[REDACTED]"}')
        self.assertTrue(context.exception.metadata["credential_redacted"])
        self.connection.request.assert_called_once()

    def test_partial_and_non_json_responses_preserve_body(self):
        body = b'{"synthetic":'
        self.http_response.read.side_effect = http.client.IncompleteRead(body)
        with self.assertRaisesRegex(ProviderError, "body was interrupted") as context:
            self.provider.complete(FIXTURE_PROMPT)
        self.assertEqual(context.exception.response_body, body)
        self.http_response.read.side_effect = None
        self.http_response.read.return_value = body
        with self.assertRaisesRegex(ProviderError, "not valid JSON") as context:
            self.provider.complete(FIXTURE_PROMPT)
        self.assertEqual(context.exception.response_body, body)

    def test_runner_preserves_parsed_and_incomplete_attempts(self):
        body = response_body()
        incomplete = response_body("synthetic partial text", status="incomplete")
        self.http_response.read.side_effect = [body, incomplete]
        pair = Pair("synthetic-pair", "Synthetic A", "Synthetic B")
        # All files in this fixture are synthetic and disappear with the temporary directory.
        with TemporaryDirectory() as path:
            directory, failures = run_experiment([pair], self.provider, Path(path))
            self.assertEqual(failures, 1)
            first = directory / pair.pair_id / "direct-v1"
            second = directory / pair.pair_id / "structured-v1"
            self.assertEqual((first / "response_body.txt").read_bytes(), body)
            self.assertEqual(read_json(first / "answer.json"), json.loads(FIXTURE_ANSWER))
            self.assertEqual((second / "response_body.txt").read_bytes(), incomplete)
            self.assertEqual((second / "raw.txt").read_text(encoding="utf-8"), "synthetic partial text")
            self.assertFalse((second / "answer.json").exists())
            attempt = read_json(second / "attempt.json")
            self.assertEqual(attempt["status"], "incomplete_output")
            self.assertEqual(attempt["response_metadata"]["usage"], FIXTURE_USAGE)
            self.assertEqual(read_json(directory / "run.json")["returned_models"],
                             ["fixture-returned-model"])

    def test_missing_key_and_missing_confirmation_make_no_requests(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is missing"):
                OpenAIProvider()
        with patch("sys.stderr"):
            self.assertEqual(main(["live"]), 1)
        self.https.assert_not_called()


if __name__ == "__main__":
    unittest.main()
