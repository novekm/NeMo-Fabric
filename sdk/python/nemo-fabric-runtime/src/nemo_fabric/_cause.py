# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A safe cause for a failed model request.

An adapter that cannot show the target's error text, because it may carry a credential, a URL or prompt content, can
still say what kind of failure it was: a small object with a fixed set of classes and fields. Every layer that carries
it checks the same rules and drops what does not pass, so a token cannot travel in a field. The same rules are in
``crates/fabric-core/src/cause.rs`` (kept in step by a test) and in the Strands adapter.
"""

from __future__ import annotations

import re
from typing import Any

CAUSE_CLASSES = ("model_call_failed", "model_call_unreachable")
PROVIDER_ERROR_CODES = (
    "AccessDeniedException",
    "ExpiredTokenException",
    "InternalServerException",
    "InvalidSignatureException",
    "ModelErrorException",
    "ModelNotReadyException",
    "ModelStreamErrorException",
    "ModelTimeoutException",
    "ResourceNotFoundException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ThrottlingException",
    "TooManyRequestsException",
    "UnrecognizedClientException",
    "ValidationException",
)
NETWORK_ERRORS = (
    "TLS_NO_ALPN",
    "ECONNREFUSED",
    "ENOTFOUND",
    "ETIMEDOUT",
    "ECONNRESET",
    "EACCES",
)
REASONS = (
    "access_denied",
    "invalid_api_key",
    "max_tokens_exceeds_limit",
    "model_end_of_life",
    "model_identifier_invalid",
    "on_demand_throughput_unsupported",
    "throttled",
    "tool_use_streaming_unsupported",
)
FIELDS = (
    "class",
    "provider",
    "model",
    "http_status",
    "provider_error_code",
    "network_error",
    "reason",
)
_PROVIDER = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")


def safe_cause_detail(value: Any) -> dict[str, Any] | None:
    """The cause when ``value`` has exactly the allowed shape, and ``None`` otherwise."""

    if not isinstance(value, dict) or set(value) - set(FIELDS):
        return None
    if value.get("class") not in CAUSE_CLASSES:
        return None
    for key, field in value.items():
        if key == "class":
            continue
        if key == "provider":
            ok = isinstance(field, str) and _PROVIDER.fullmatch(field) is not None
        elif key == "model":
            ok = isinstance(field, str) and _MODEL.fullmatch(field) is not None
        elif key == "http_status":
            ok = type(field) is int and 100 <= field <= 599
        elif key == "provider_error_code":
            ok = isinstance(field, str) and field in PROVIDER_ERROR_CODES
        elif key == "network_error":
            ok = isinstance(field, str) and field in NETWORK_ERRORS
        elif key == "reason":
            ok = isinstance(field, str) and field in REASONS
        else:
            ok = False
        if not ok:
            return None
    return dict(value)


def describe_cause(detail: dict[str, Any]) -> str:
    """One line for a message, e.g. ``model_call_failed provider=bedrock http_status=403``."""

    parts = [str(detail["class"])]
    parts += [f"{key}={detail[key]}" for key in FIELDS[1:] if key in detail]
    return " ".join(parts)
