import json
from dataclasses import dataclass
from typing import Optional, Protocol

from .dataset import Pair


@dataclass(frozen=True)
class Response:
    text: str
    metadata: dict
    response_body: Optional[bytes] = None


class ProviderError(Exception):
    def __init__(
        self, message: str, raw: Optional[str] = None, *,
        response_body: Optional[bytes] = None, metadata: Optional[dict] = None,
        status: str = "provider_error",
    ):
        super().__init__(message)
        self.raw = raw
        self.response_body = response_body
        self.metadata = metadata
        self.status = status


class Provider(Protocol):
    name: str
    model: str
    parameters: dict
    is_mock: bool

    def complete(self, prompt: str) -> Response:
        ...


class MockProvider:
    name = "deterministic-mock"
    model = "synthetic-v1"
    parameters = {}
    is_mock = True

    def complete(self, prompt: str) -> Response:
        if "<Paper A>\nSYNTHETIC" not in prompt or "<Paper B>\nSYNTHETIC" not in prompt:
            raise ProviderError("mock provider requires synthetic input")
        return Response(json.dumps({
            "conflicting_claim": "Synthetic placeholder disagreement for exercising the software.",
            "conflict_type": "methodological_disagreement",
            "explanation": "The fictional procedures differ. This is a fixed test response.",
        }), {})


def synthetic_pairs() -> list:
    return [
        Pair(f"synthetic-pair{i}", f"SYNTHETIC fixture {i}, text A.", f"SYNTHETIC fixture {i}, text B.")
        for i in range(1, 4)
    ]
