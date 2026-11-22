# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed invocation can say why through a safe cause, and a token in the adapter's error text never reaches the caller."""

import json

import pytest
from nemo_fabric import Fabric, FabricRuntimeError, RunRequest

TOKEN = "bedrock-api-key-FAKETOKEN0123456789abcdefABCDEF"
CAUSE = {
    "class": "model_call_failed",
    "provider": "bedrock",
    "model": "nvidia.nemotron-super-3-120b",
    "http_status": 403,
    "provider_error_code": "AccessDeniedException",
}


async def _failed_invoke(shim_config, hermes_shim_agent_dir, failure):
    client = Fabric()
    runtime = await client.start_runtime(shim_config, base_dir=hermes_shim_agent_dir)
    try:
        with pytest.raises(FabricRuntimeError) as caught:
            await runtime.invoke(
                request=RunRequest(
                    input="hi",
                    context={"model_call_failure": failure},
                )
            )
    finally:
        await runtime.stop()
    return caught.value


async def test_a_failed_invoke_carries_a_safe_cause(shim_config, hermes_shim_agent_dir):
    error = await _failed_invoke(shim_config, hermes_shim_agent_dir, CAUSE)
    assert error.code == "strands_session_failed"
    assert error.details == {"cause_detail": CAUSE}
    assert "FAKETOKEN" not in str(error) + json.dumps(error.details)


@pytest.mark.parametrize(
    "bad",
    [
        {"class": "model_call_failed", "provider": TOKEN},
        {"class": "model_call_failed", "provider_error_code": TOKEN},
        {"class": "model_call_failed", "message": TOKEN},
        {"class": TOKEN},
    ],
)
async def test_a_cause_that_carries_a_token_is_dropped(shim_config, hermes_shim_agent_dir, bad):
    error = await _failed_invoke(shim_config, hermes_shim_agent_dir, bad)
    assert error.code == "strands_session_failed"
    assert not error.details
    assert "FAKETOKEN" not in str(error) + json.dumps(error.details or {})
