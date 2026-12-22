"""Credential-safe validation failures for request routes accepting account details."""
from __future__ import annotations

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

# Pydantic locations can include arbitrary attacker-controlled extra field names.
_FIELDS = frozenset({
    "body", "path", "query", "header", "cookie",
    "tenant_id", "target_id", "user_id", "name", "username", "password", "role",
})
_TYPES = frozenset({
    "missing", "string_too_short", "string_too_long", "value_error",
    "extra_forbidden", "json_invalid", "string_type", "model_attributes_type", "model_type",
})
_MESSAGES = {
    "missing": "Required field missing",
    "string_too_short": "Value too short",
    "string_too_long": "Value too long",
    "extra_forbidden": "Unexpected field",
    "json_invalid": "Invalid JSON",
    "string_type": "Expected string",
}


class CredentialSafeRoute(APIRoute):
    """Never return validation input/body/context or custom exception messages."""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                errors = []
                for error in exc.errors():
                    loc = [
                        part if isinstance(part, str) and part in _FIELDS else "field"
                        for part in error.get("loc", ())
                    ]
                    kind = error.get("type")
                    if kind not in _TYPES:
                        kind = "validation_error"
                    errors.append({
                        "loc": loc,
                        "type": kind,
                        "msg": _MESSAGES.get(kind, "Invalid request field"),
                    })
                return JSONResponse(status_code=422, content={"detail": errors})

        return handler
