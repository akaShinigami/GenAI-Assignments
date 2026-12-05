from .http_json import JsonAPI
from .provider import ProviderError, Response


HOST = "api.openai.com"
MODEL = "gpt-6-luna"


class OpenAIProvider:
    name = "openai-responses"
    model = MODEL
    is_mock = False

    def __init__(self) -> None:
        self._api = JsonAPI("OpenAI", HOST, "OPENAI_API_KEY", "Authorization", "Bearer ")
        self.parameters = {
            "service_tier": "default",
            "reasoning": {"effort": "none"},
            "max_output_tokens": 500,
            "tools": [],
            "store": False,
        }

    def check_access(self) -> None:
        data, body, metadata = self._api.request("GET", f"/v1/models/{self.model}")
        if data.get("id") != self.model:
            raise ProviderError("OpenAI model lookup did not return the requested model",
                                response_body=body, metadata=metadata)

    def complete(self, prompt: str) -> Response:
        data, body, metadata = self._api.request(
            "POST", "/v1/responses", {"model": self.model, "input": prompt, **self.parameters}
        )
        metadata.update(
            response_id=data.get("id"),
            model=data.get("model"),
            usage=data.get("usage"),
            service_tier=data.get("service_tier"),
            response_status=data.get("status"),
            incomplete_details=data.get("incomplete_details"),
        )
        output = data.get("output")
        messages = [
            item["content"] for item in output
            if isinstance(item, dict) and item.get("type") == "message"
            and item.get("role") == "assistant" and isinstance(item.get("content"), list)
        ] if isinstance(output, list) else []
        text = "".join(
            part["text"] for message in messages for part in message
            if isinstance(part, dict) and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
        )
        status = data.get("status")
        if status != "completed":
            raise ProviderError(f"OpenAI generation ended with status {status!r}", raw=text or None,
                                response_body=body, metadata=metadata,
                                status="incomplete_output" if status == "incomplete" else "provider_error")
        if not text.strip():
            raise ProviderError("OpenAI completed the request without assistant output text",
                                raw=text, response_body=body, metadata=metadata, status="invalid_output")
        return Response(text, metadata, body)
