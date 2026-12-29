"""
Token pass-through for upstream endpoints that authenticate each caller.

No token for these endpoints is stored here. For any request whose model starts
with one of the PASSTHROUGH_ENDPOINTS prefixes, the caller's own bearer token
(Authorization: Bearer <token>, or x-api-key) is copied into the upstream call's
api_key. Requests without a token are rejected with 401 before anything is sent
upstream, and the upstream itself rejects invalid tokens.

LiteLLM loads `proxy_handler_instance` through `litellm_settings.callbacks` in
dynamic_litellm_config.yaml; proxy.py imports PASSTHROUGH_ENDPOINTS to build the
matching wildcard routes.
"""

from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger

# Clients call these as "<prefix>/<upstream model id>", e.g. "fau-chat/gpt-oss-120b".
PASSTHROUGH_ENDPOINTS = [
    {
        "name": "fau-chat",
        "prefix": "fau-chat",
        "api_base": "https://chat.hpc.fau.edu/api/v1",
    },
]

# Never sent upstream: the hook always replaces it or rejects the request.
PLACEHOLDER_KEY = "token-passthrough-required"


def _caller_token(headers):
    headers = {k.lower(): v for k, v in (headers or {}).items()}
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    return headers.get("x-api-key", "").strip() or None


def _matching_endpoint(model):
    if not isinstance(model, str):
        return None
    for endpoint in PASSTHROUGH_ENDPOINTS:
        if model.startswith(endpoint["prefix"] + "/"):
            return endpoint
    return None


class TokenPassthrough(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        endpoint = _matching_endpoint(data.get("model"))
        if endpoint is None:
            return data

        raw_headers = (data.get("secret_fields") or {}).get("raw_headers")
        token = _caller_token(raw_headers)
        if token is None:
            raise HTTPException(
                status_code=401,
                detail=f"Model '{data.get('model')}' requires your own "
                f"{endpoint['name']} API token as 'Authorization: Bearer <token>'.",
            )
        data["api_key"] = token
        return data


proxy_handler_instance = TokenPassthrough()
