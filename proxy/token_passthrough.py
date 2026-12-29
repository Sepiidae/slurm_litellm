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

import base64

import httpx
from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.types.utils import ImageObject, ImageResponse

# Clients call these as "<prefix>/<upstream model id>", e.g. "fau-chat/gpt-oss-120b".
PASSTHROUGH_ENDPOINTS = [
    {
        "name": "fau-chat",
        "prefix": "fau-chat",
        "api_base": "https://chat.hpc.fau.edu/api/v1",
    },
]

# Image models served by Open WebUI's own /images/generations route, which ignores
# the model name (it uses its configured default) and returns file links instead of
# the OpenAI response shape. FauChatImages adapts it. Exposed as "<prefix>/<name>".
OWUI_IMAGE_MODELS = [
    {"name": "flux1-dev", "endpoint": "fau-chat"},
]
OWUI_IMAGE_PROVIDER = "owui_image"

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


class FauChatImages(CustomLLM):
    """OpenAI-style image generation on top of Open WebUI's /images/generations."""

    async def aimage_generation(self, model, prompt, model_response, api_key, api_base,
                                optional_params, logging_obj, timeout=None, client=None):
        if not api_key or api_key == PLACEHOLDER_KEY:
            raise CustomLLMError(status_code=401, message="Caller token required")
        base = api_base.rstrip("/")
        origin = str(httpx.URL(base).copy_with(path="", query=None))
        headers = {"Authorization": f"Bearer {api_key}"}
        body = {"prompt": prompt}
        for key in ("size", "n"):
            if optional_params.get(key) is not None:
                body[key] = optional_params[key]

        async with httpx.AsyncClient(timeout=timeout or 300) as http:
            resp = await http.post(f"{base}/images/generations", json=body, headers=headers)
            if resp.status_code != 200:
                raise CustomLLMError(status_code=resp.status_code, message=resp.text[:500])
            images = []
            for item in resp.json():
                url = item["url"]
                if url.startswith("/"):
                    url = origin + url
                img = await http.get(url, headers=headers)
                if img.status_code != 200:
                    raise CustomLLMError(status_code=img.status_code, message=img.text[:500])
                images.append(ImageObject(b64_json=base64.b64encode(img.content).decode()))

        model_response.data = images
        return model_response


image_handler_instance = FauChatImages()
