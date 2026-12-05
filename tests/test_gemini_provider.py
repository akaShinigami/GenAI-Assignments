import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.cli import main
from src.dataset import Pair
from src.experiment import run_experiment
from src.gemini_provider import GeminiProvider
from src.provider import ProviderError
from src.schema import read_json


FIXTURE_KEY = "fixture-gemini-key-for-mocked-http"
FIXTURE_ANSWER = {
    "conflicting_claim": "The synthetic claims differ.",
    "conflict_type": "contradictory_results",
    "explanation": "The first fixture says yes. The second fixture says no.",
}
FIXTURE_USAGE = {"promptTokenCount": 17, "candidatesTokenCount": 33, "totalTokenCount": 50}
VERSION = "gemini-fixture-version"


def candidate_body(text: str, reason: str = "STOP") -> bytes:
    return json.dumps({
        "responseId": "fixture-response",
        "modelVersion": VERSION,
        "usageMetadata": FIXTURE_USAGE,
        "candidates": [{
            "finishReason": reason,
            "content": {"role": "model", "parts": [
                {"text": "Synthetic thought fixture", "thought": True},
                {"text": text},
            ]},
        }],
    }).encode("utf-8")


class GeminiProviderTests(unittest.TestCase):
    def setUp(self):
        keys = patch.dict(os.environ, {"GEMINI_API_KEY": FIXTURE_KEY})
        https = patch("src.http_json.http.client.HTTPSConnection")
        keys.start()
        self.addCleanup(keys.stop)
        self.https = https.start()
        self.addCleanup(https.stop)
        self.connection = self.https.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.getheader.return_value = None
        self.provider = GeminiProvider()

    def test_metadata_lookup_checks_requested_model_and_method(self):
        body = {"name": "models/gemini-3.1-flash-lite", "version": "001",
                "supportedGenerationMethods": ["generateContent"]}
        self.response.read.return_value = json.dumps(body).encode("utf-8")
        self.assertEqual(self.provider.check_access(), body)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("GET", "/v1beta/models/gemini-3.1-flash-lite"))
        self.assertIsNone(kwargs["body"])
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], FIXTURE_KEY)
        body["supportedGenerationMethods"] = ["countTokens"]
        self.response.read.return_value = json.dumps(body).encode("utf-8")
        with self.assertRaisesRegex(ProviderError, "did not confirm"):
            self.provider.check_access()

    def test_requests_keep_settings_fixed_and_preserve_usage_and_model(self):
        answer = json.dumps(FIXTURE_ANSWER)
        raw_body = candidate_body(answer)
        self.response.read.return_value = raw_body
        for prompt in ("Synthetic A", "Synthetic B"):
            result = self.provider.complete(prompt)
            self.assertEqual(result.text, answer)
            self.assertEqual(result.response_body, raw_body)
            self.assertEqual(result.metadata["usage"], FIXTURE_USAGE)
            self.assertEqual(result.metadata["model"], VERSION)
            args, kwargs = self.connection.request.call_args
            self.https.assert_called_with("generativelanguage.googleapis.com", timeout=60)
            self.assertEqual(args, ("POST", "/v1beta/models/gemini-3.1-flash-lite:generateContent"))
            self.assertEqual(json.loads(kwargs["body"]), {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"candidateCount": 1, "maxOutputTokens": 500,
                                     "thinkingConfig": {"thinkingLevel": "MINIMAL", "includeThoughts": False}},
                "tools": [],
            })
        self.assertEqual(self.connection.request.call_count, 2)

    def test_blocked_prompt_keeps_provider_feedback(self):
        body = b'{"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":17}}'
        self.response.read.return_value = body
        with self.assertRaisesRegex(ProviderError, "did not return one candidate") as context:
            self.provider.complete("Synthetic prompt")
        error = context.exception
        self.assertEqual(error.status, "invalid_output")
        self.assertEqual(error.response_body, body)
        self.assertEqual(error.metadata["prompt_feedback"]["blockReason"], "SAFETY")

    def test_quota_error_preserved_without_retry_or_fallback(self):
        self.response.status = 429
        self.response.read.return_value = json.dumps({"error": {
            "status": "RESOURCE_EXHAUSTED", "message": f"Mock quota error for {FIXTURE_KEY}",
        }}).encode("utf-8")
        with self.assertRaisesRegex(ProviderError, "HTTP 429") as context:
            self.provider.complete("Synthetic prompt")
        self.connection.request.assert_called_once()
        self.assertEqual(context.exception.metadata["http_status"], 429)
        self.assertTrue(context.exception.metadata["credential_redacted"])
        self.assertNotIn(FIXTURE_KEY.encode(), context.exception.response_body)

    def test_runner_retains_truncation_invalid_json_and_valid_output(self):
        good = candidate_body(json.dumps(FIXTURE_ANSWER))
        invalid = candidate_body("Synthetic malformed text.")
        truncated = candidate_body("Synthetic partial text", "MAX_TOKENS")
        self.response.read.side_effect = [good, invalid, truncated, good]
        pairs = [Pair(f"synthetic-pair{i}", "Synthetic A", "Synthetic B") for i in (1, 2)]
        with TemporaryDirectory() as location:
            run, failures = run_experiment(pairs, self.provider, Path(location))
            self.assertEqual(failures, 2)
            self.assertEqual(read_json(run / "run.json")["returned_models"], [VERSION])
            first = run / pairs[0].pair_id / "direct-v1"
            second = run / pairs[0].pair_id / "structured-v1"
            third = run / pairs[1].pair_id / "direct-v1"
            self.assertEqual(read_json(first / "answer.json"), FIXTURE_ANSWER)
            for attempt, body, status in (
                (second, invalid, "invalid_output"), (third, truncated, "incomplete_output"),
            ):
                self.assertEqual((attempt / "response_body.txt").read_bytes(), body)
                self.assertFalse((attempt / "answer.json").exists())
                record = read_json(attempt / "attempt.json")
                self.assertEqual(record["status"], status)
                self.assertEqual(record["response_metadata"]["usage"], FIXTURE_USAGE)

    def test_missing_credential_and_free_tier_confirmation_block_live_requests(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), patch("sys.stderr"):
            self.assertEqual(main(["check-api"]), 1)
            self.assertEqual(main(["live", "--confirm"]), 1)
        self.https.assert_not_called()


if __name__ == "__main__":
    unittest.main()
