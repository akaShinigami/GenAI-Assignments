from .http_json import JsonAPI
from .provider import ProviderError, Response


MODEL = "gemini-3.1-flash-lite"
MODEL_PATH = f"/v1beta/models/{MODEL}"


class GeminiProvider:
    name = "google-gemini"
    model = MODEL
    is_mock = False

    def __init__(self) -> None:
        self._api = JsonAPI("Gemini", "generativelanguage.googleapis.com", "GEMINI_API_KEY",
                            "x-goog-api-key")
        self.parameters = {
            "generationConfig": {
                "candidateCount": 1,
                "maxOutputTokens": 500,
                "thinkingConfig": {"thinkingLevel": "MINIMAL", "includeThoughts": False},
            },
            "tools": [],
        }

    def check_access(self) -> dict:
        data, body, metadata = self._api.request("GET", MODEL_PATH)
        methods = data.get("supportedGenerationMethods")
        if (data.get("name") != f"models/{self.model}" or not isinstance(methods, list)
                or "generateContent" not in methods):
            raise ProviderError("Gemini model lookup did not confirm the requested model and generateContent",
                                response_body=body, metadata=metadata)
        return data

    def complete(self, prompt: str) -> Response:
        data, body, metadata = self._api.request("POST", f"{MODEL_PATH}:generateContent", {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            **self.parameters,
        })
        metadata.update(
            response_id=data.get("responseId"),
            model=data.get("modelVersion"),
            usage=data.get("usageMetadata"),
            prompt_feedback=data.get("promptFeedback"),
            model_status=data.get("modelStatus"),
        )
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
            raise ProviderError("Gemini did not return one candidate. See the response body for details.",
                                response_body=body, metadata=metadata, status="invalid_output")
        candidate = candidates[0]
        reason = candidate.get("finishReason")
        metadata["finish_reason"] = reason
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        text = "".join(
            part["text"] for part in parts
            if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
        ) if isinstance(parts, list) else ""
        if reason != "STOP":
            raise ProviderError(f"Gemini candidate finished with reason {reason!r}", raw=text or None,
                                response_body=body, metadata=metadata,
                                status="incomplete_output" if reason == "MAX_TOKENS" else "invalid_output")
        if not text.strip():
            raise ProviderError("Gemini completed the request without model output text",
                                raw=text, response_body=body, metadata=metadata, status="invalid_output")
        return Response(text, metadata, body)
