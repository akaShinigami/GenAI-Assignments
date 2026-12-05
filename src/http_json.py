import http.client
import json
import os
from typing import Optional

from .provider import ProviderError


class JsonAPI:
    """Make one HTTPS request and retain the response body for the run log."""

    def __init__(self, name: str, host: str, env_var: str, key_header: str, prefix: str = ""):
        key = os.environ.get(env_var, "").strip()
        if not key:
            raise ValueError(f"{env_var} is missing from the process environment")
        if any(not 33 <= ord(character) <= 126 for character in key):
            raise ValueError(f"{env_var} contains invalid header characters")
        self._key = key
        self.name = name
        self.host = host
        self.key_header = key_header
        self.prefix = prefix

    def _redact_body(self, body: bytes, metadata: dict) -> bytes:
        for secret in (self._key, json.dumps(self._key)[1:-1]):
            encoded = secret.encode("ascii")
            if encoded in body:
                body = body.replace(encoded, b"[REDACTED]")
                metadata["credential_redacted"] = True
        return body

    def request(
        self, method: str, path: str, payload: Optional[dict] = None
    ) -> tuple[dict, bytes, dict]:
        headers = {self.key_header: self.prefix + self._key, "Accept": "application/json"}
        request_body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        connection = http.client.HTTPSConnection(self.host, timeout=60)
        metadata = {}
        try:
            connection.request(method, path, body=request_body, headers=headers)
            response = connection.getresponse()
            request_id = response.getheader("x-request-id")
            metadata = {
                "http_status": response.status,
                "request_id": request_id.replace(self._key, "[REDACTED]") if request_id else None,
            }
            body = response.read()
        except http.client.IncompleteRead as error:
            partial = self._redact_body(error.partial, metadata)
            raise ProviderError(f"{self.name} response body was interrupted", response_body=partial,
                                metadata=metadata) from None
        except (OSError, http.client.HTTPException) as error:
            detail = str(error).replace(self._key, "[REDACTED]")
            raise ProviderError(f"{self.name} connection failed ({type(error).__name__}): {detail}",
                                metadata=metadata) from None
        finally:
            connection.close()

        body = self._redact_body(body, metadata)
        if not 200 <= response.status < 300:
            raise ProviderError(f"{self.name} {method} {path} returned HTTP {response.status}",
                                response_body=body, metadata=metadata)
        try:
            data = json.loads(body)
        except ValueError:
            raise ProviderError(f"{self.name} response body was not valid JSON",
                                response_body=body, metadata=metadata) from None
        if not isinstance(data, dict):
            raise ProviderError(f"{self.name} response body was not a JSON object",
                                response_body=body, metadata=metadata)
        return data, body, metadata
