# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A safe cause for a failed model request: shape, carriage through the server protocol, and no token in any field."""

import json
from pathlib import Path

import pytest
from nemo_fabric._cause import (
    CAUSE_CLASSES,
    NETWORK_ERRORS,
    PROVIDER_ERROR_CODES,
    REASONS,
    describe_cause,
    safe_cause_detail,
)
from nemo_fabric.errors import FabricRuntimeError, _runtime_error
from nemo_fabric.runtime_server.protocol import ProtocolError, envelope, validate_response

TOKEN = "bedrock-api-key-FAKETOKEN0123456789abcdefABCDEF"
CAUSE = {
    "class": "model_call_failed",
    "provider": "bedrock",
    "model": "nvidia.nemotron-super-3-120b",
    "http_status": 403,
    "provider_error_code": "AccessDeniedException",
}
BAD = [
    {"class": "model_call_failed", "provider": TOKEN},
    {"class": "model_call_failed", "model": f"{TOKEN}?X-Amz-Signature=1"},
    {"class": "model_call_failed", "provider_error_code": TOKEN},
    {"class": "model_call_failed", "provider_error_code": "AKIAIOSFODNN7EXAMPLE"},
    {"class": "model_call_failed", "network_error": TOKEN},
    {"class": "model_call_failed", "http_status": TOKEN},
    {"class": "model_call_failed", "http_status": 99},
    {"class": "model_call_failed", "http_status": True},
    {"class": "model_call_failed", "message": TOKEN},
    {"class": "model_call_failed", "reason": TOKEN},
    {"class": "model_call_failed", "reason": "invalid_api_key extra"},
    {"class": TOKEN},
    TOKEN,
]


def test_the_allowed_shape_passes_and_is_described():
    assert safe_cause_detail(CAUSE) == CAUSE
    assert describe_cause(CAUSE) == (
        "model_call_failed provider=bedrock model=nvidia.nemotron-super-3-120b "
        "http_status=403 provider_error_code=AccessDeniedException"
    )


@pytest.mark.parametrize("bad", BAD)
def test_a_token_cannot_pass_in_any_field(bad):
    assert safe_cause_detail(bad) is None


def test_the_server_envelope_carries_a_valid_cause_and_drops_a_bad_one():
    ok = envelope("invoke", None, changed=None, error=ProtocolError("invoke_failed", "invoke", cause="strands_session_failed", cause_detail=CAUSE), effects="unknown")
    assert ok["error"]["cause_detail"] == CAUSE
    assert ok["error"]["message"].endswith("Cause: strands_session_failed.")
    for bad in BAD:
        dropped = envelope("invoke", None, changed=None, error=ProtocolError("invoke_failed", "invoke", cause_detail=bad), effects="unknown")
        assert "cause_detail" not in dropped["error"]
        assert "FAKETOKEN" not in json.dumps(dropped)


def test_the_client_check_keeps_a_valid_cause_and_strips_a_bad_one():
    base = envelope("invoke", None, changed=None, error=ProtocolError("invoke_failed", "invoke"), effects="unknown")
    base["error"]["cause_detail"] = dict(CAUSE)
    validate_response(base, "invoke")
    assert base["error"]["cause_detail"] == CAUSE
    for bad in BAD:
        response = envelope("invoke", None, changed=None, error=ProtocolError("invoke_failed", "invoke"), effects="unknown")
        response["error"]["cause_detail"] = bad
        validate_response(response, "invoke")
        assert "cause_detail" not in response["error"]
        assert "FAKETOKEN" not in json.dumps(response)


class _NativeError(RuntimeError):
    def __init__(self, details):
        super().__init__("adapter lifecycle invoke failed")
        self.code = "strands_session_failed"
        self.details = details


def test_the_sdk_error_keeps_a_safe_cause_in_details():
    failure = _runtime_error(_NativeError({"cause_detail": CAUSE, "other": TOKEN}), stage="invoke")
    assert isinstance(failure, FabricRuntimeError)
    assert failure.code == "strands_session_failed"
    assert failure.details == {"cause_detail": CAUSE}
    for bad in BAD:
        dropped = _runtime_error(_NativeError({"cause_detail": bad}), stage="invoke")
        assert dropped.details == {}
        assert "FAKETOKEN" not in repr(dropped.details) + str(dropped)


def test_the_rules_match_the_core_crate_and_the_adapter():
    root = Path(__file__).resolve().parents[3]
    core = (root / "crates/fabric-core/src/cause.rs").read_text()
    adapter = (root / "adapters/typescript/strands/src/cause.ts").read_text()
    for name in (*CAUSE_CLASSES, *PROVIDER_ERROR_CODES, *NETWORK_ERRORS, *REASONS):
        assert f'"{name}"' in core, name
        assert name in adapter, name
