# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start an agent package inside an OpenShell sandbox made for the run."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import nemo_fabric.sandbox_start as sandbox_start
import pytest
from nemo_fabric import Fabric, FabricConfigError, FabricRuntimeError, RuntimeStatus

ENVIRONMENT = {
    "provider": "openshell",
    "connection": {"gateway": "http://127.0.0.1:18080"},
    "settings": {"image": "sha256:" + "0" * 64, "command": ["fabric-agent-ctl", "serve"]},
    "env": {"ADAPTER_PYTHON": "/opt/fabric/bin/python"},
}


def _report(tmp_path: Path, *parts: str, with_file: bool = True):
    digests = []
    for part in parts:
        folder = tmp_path / "policies" / part
        (folder / "openshell").mkdir(parents=True)
        if with_file:
            (folder / "openshell" / "policy.yaml").write_text(f"# {part}\nversion: 1\n")
        digests.append(SimpleNamespace(address=f"$/policies/{part}", path=str(folder)))
    return SimpleNamespace(digests=digests)


def test_the_policy_is_the_one_the_package_carries(tmp_path):
    text, source = sandbox_start.resolve_policy(_report(tmp_path, "net"), {})
    assert text.startswith("# net")
    assert source == "package policy $/policies/net"


def test_a_given_policy_wins_over_the_package_policy(tmp_path):
    report = _report(tmp_path, "net")
    given = tmp_path / "given.yaml"
    given.write_text("# given\n")
    assert sandbox_start.resolve_policy(report, {"policy_yaml": "# inline"})[0] == "# inline"
    assert sandbox_start.resolve_policy(report, {"policy_file": str(given)})[0] == "# given\n"


def test_two_package_policies_are_refused_not_merged(tmp_path):
    with pytest.raises(FabricConfigError) as caught:
        sandbox_start.resolve_policy(_report(tmp_path, "net", "files"), {})
    assert caught.value.code == "sandbox_requirements_unmet"
    assert "$/policies/net" in str(caught.value) and "policy_file" in str(caught.value)


def test_no_policy_source_means_the_default_policy(tmp_path):
    assert sandbox_start.resolve_policy(_report(tmp_path), {})[0] is None
    assert sandbox_start.resolve_policy(_report(tmp_path, "x", with_file=False), {})[0] is None


def test_a_missing_policy_file_is_named(tmp_path):
    with pytest.raises(FabricConfigError, match="cannot be read"):
        sandbox_start.resolve_policy(_report(tmp_path), {"policy_file": str(tmp_path / "no.yaml")})


def test_preflight_names_each_missing_thing(monkeypatch):
    monkeypatch.delenv(sandbox_start.PROVIDER_ENV, raising=False)
    monkeypatch.setattr(sandbox_start.shutil, "which", lambda name: None)
    monkeypatch.delenv("SANDBOX_TEST_NAME", raising=False)
    problems = sandbox_start.preflight(
        {"settings": {}, "connection": {}, "env_names": ["SANDBOX_TEST_NAME"]}
    )
    text = " | ".join(problems)
    for expected in ("provider program", "settings.image", "connection.gateway", "SANDBOX_TEST_NAME"):
        assert expected in text


def test_preflight_names_an_unreachable_gateway(monkeypatch):
    monkeypatch.setattr(sandbox_start, "provider_binary", lambda: "/bin/true")
    problems = sandbox_start.preflight(
        {"settings": {"image": "sha256:" + "0" * 64}, "connection": {"gateway": "http://127.0.0.1:1"}}
    )
    assert len(problems) == 1 and "does not answer" in problems[0]


def test_an_unpinned_image_is_named(monkeypatch):
    monkeypatch.setattr(sandbox_start, "provider_binary", lambda: "/bin/true")
    problems = sandbox_start.preflight(
        {"settings": {"image": "sbx:1"}, "connection": {"gateway": "http://127.0.0.1:1"}}
    )
    assert any("pinned" in problem and "sbx:1" in problem for problem in problems)


def test_the_environment_must_be_the_openshell_provider():
    with pytest.raises(FabricConfigError, match="openshell"):
        sandbox_start.environment_mapping({"provider": "local"})


@pytest.fixture(name="sandbox_client")
def sandbox_client_fixture(monkeypatch):
    monkeypatch.setattr(sandbox_start, "preflight", lambda block: [])
    client = Fabric()
    handle = MagicMock(name="handle")
    client.prepare_environment = AsyncMock(return_value=handle)
    client.release_environment = AsyncMock()
    client.check = AsyncMock(
        return_value=MagicMock(to_mapping=lambda: {"outcome": "passed"})
    )
    runtime = MagicMock(name="runtime", status=RuntimeStatus.ACTIVE)
    client.start_runtime_in = AsyncMock(return_value=runtime)
    return client, handle, runtime


async def test_one_call_makes_the_sandbox_and_starts_inside_it(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir, tmp_path
):
    client, handle, runtime = sandbox_client
    policy = tmp_path / "policy.yaml"
    policy.write_text("# from file\nversion: 1\n")
    block = {**ENVIRONMENT, "settings": {**ENVIRONMENT["settings"], "policy_file": str(policy)}}

    started = await client.start_agent_package(
        package_dir,
        shim_config,
        base_dir=hermes_shim_agent_dir,
        options={"variables": {"timeout": 300}},
        environment=block,
    )

    assert started is runtime
    prepared = client.prepare_environment.await_args.args[0].environment
    assert prepared.provider == "openshell" and prepared.ownership == "fabric_owned"
    assert prepared.settings["policy_yaml"].startswith("# from file")
    assert "policy_file" not in prepared.settings
    client.start_runtime_in.assert_awaited_once()
    assert client.start_runtime_in.await_args.args[1] is handle
    assert started._owned_environment == (client, handle)
    client.release_environment.assert_not_awaited()


async def test_a_failed_start_releases_the_sandbox_and_names_the_next_step(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    client, handle, _ = sandbox_client
    client.start_runtime_in.side_effect = FabricRuntimeError(
        "task command rejected during start (unknown effects)", stage="start"
    )
    block = {**ENVIRONMENT, "env": {}}

    with pytest.raises(FabricRuntimeError) as caught:
        await client.start_agent_package(
            package_dir, shim_config, base_dir=hermes_shim_agent_dir,
            options={"variables": {"timeout": 300}}, environment=block,
        )

    assert "ADAPTER_PYTHON" in str(caught.value)
    assert "does not inherit" in str(caught.value)
    client.release_environment.assert_awaited_once_with(handle)


async def test_a_package_the_check_denies_makes_no_sandbox(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    client, _, _ = sandbox_client
    with pytest.raises(FabricConfigError) as caught:
        await client.start_agent_package(
            package_dir, shim_config, base_dir=hermes_shim_agent_dir,
            options={"variables": {"timeout": 300}}, environment=ENVIRONMENT,
            check=lambda report: {"decision": "deny"},
        )
    assert caught.value.code == "package_check_denied"
    client.prepare_environment.assert_not_awaited()


async def test_missing_requirements_stop_before_a_sandbox_is_made(
    monkeypatch, package_dir, shim_config, hermes_shim_agent_dir
):
    monkeypatch.setattr(sandbox_start, "provider_binary", lambda: None)
    client = Fabric()
    client.prepare_environment = AsyncMock()
    with pytest.raises(FabricConfigError) as caught:
        await client.start_agent_package(
            package_dir, shim_config, base_dir=hermes_shim_agent_dir,
            options={"variables": {"timeout": 300}},
            environment={"provider": "openshell", "settings": {}},
        )
    assert caught.value.code == "sandbox_requirements_unmet"
    assert len(caught.value.details["missing"]) >= 3
    client.prepare_environment.assert_not_awaited()


async def test_stopping_the_runtime_releases_the_sandbox_it_owns(
    package_dir, shim_config, hermes_shim_agent_dir
):
    client = Fabric()
    runtime = await client.start_agent_package(
        package_dir, shim_config, base_dir=hermes_shim_agent_dir,
        options={"variables": {"timeout": 300}},
    )
    handle = MagicMock(name="handle")
    owner = MagicMock(release_environment=AsyncMock())
    runtime._owned_environment = (owner, handle)
    assert runtime.owned_environment is handle

    await runtime.stop()
    await runtime.stop()

    owner.release_environment.assert_awaited_once_with(handle)
    assert runtime.owned_environment is None


def test_package_paths_are_rewritten_for_the_sandbox():
    config = {"skills": {"paths": ["/host/pkg/skills/a", "/host/pkg"]}, "x": ["/host/pkgs/b", 3]}
    assert sandbox_start.rewrite_package_paths(config, "/host/pkg", "/opt/agent/package") == {
        "skills": {"paths": ["/opt/agent/package/skills/a", "/opt/agent/package"]},
        "x": ["/host/pkgs/b", 3],
    }


def test_a_credential_is_never_given_to_the_sandbox_as_a_value(monkeypatch):
    monkeypatch.setattr(sandbox_start, "provider_binary", lambda: "/bin/true")
    monkeypatch.setenv("MY_API_KEY", "not-a-secret")
    block = {
        "settings": {"image": "sha256:" + "0" * 64},
        "connection": {"gateway": "http://127.0.0.1:1"},
        "env": {"AWS_SECRET_ACCESS_KEY": "x", "AWS_REGION": "us-east-1",
                "AWS_BEARER_TOKEN_BEDROCK": "openshell:resolve:env:v1_AWS_BEARER_TOKEN_BEDROCK"},
        "env_names": ["MY_API_KEY"],
    }
    assert sandbox_start.literal_credentials(block) == ["AWS_SECRET_ACCESS_KEY", "MY_API_KEY"]
    text = " | ".join(sandbox_start.preflight(block))
    assert "AWS_SECRET_ACCESS_KEY" in text and "MY_API_KEY" in text and "settings.providers" in text
    assert "AWS_REGION" not in text and "AWS_BEARER_TOKEN_BEDROCK" not in text


POLICY_WITH_HOOKS = """network_policies:
  guardrails_hooks:
    endpoints:
      - host: "172.17.0.1"
        port: 8100
"""


def test_the_policy_must_name_the_hooks_server_endpoint():
    assert sandbox_start.policy_names_endpoint(POLICY_WITH_HOOKS, "http://172.17.0.1:8100")
    assert not sandbox_start.policy_names_endpoint(POLICY_WITH_HOOKS, "http://172.17.0.1:9000")
    assert not sandbox_start.policy_names_endpoint(POLICY_WITH_HOOKS, "http://10.0.0.5:8100")
    assert not sandbox_start.policy_names_endpoint(None, "http://172.17.0.1:8100")


async def test_the_sandbox_start_points_the_tool_call_check_at_the_named_server(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    client, _, _ = sandbox_client
    block = {**ENVIRONMENT, "settings": {**ENVIRONMENT["settings"], "policy_yaml": POLICY_WITH_HOOKS,
                                         "guardrails_url": "http://172.17.0.1:8100"}}
    # the shim harness has no nemo_guardrails setting; the helper adds the url and the identity
    await client.start_agent_package(
        package_dir, shim_config, base_dir=hermes_shim_agent_dir,
        options={"variables": {"timeout": 300}}, environment=block,
    )
    sent = client.start_runtime_in.await_args.args[0]
    setting = sent.harness.settings["nemo_guardrails"]
    assert setting["url"] == "http://172.17.0.1:8100"
    assert setting["agent_name"] and setting["agent_digest"].startswith("sha256:")
    prepared = client.prepare_environment.await_args.args[0].environment
    assert "guardrails_url" not in prepared.settings


async def test_a_policy_without_the_hooks_endpoint_stops_before_a_sandbox_is_made(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    client, _, _ = sandbox_client
    block = {**ENVIRONMENT, "settings": {**ENVIRONMENT["settings"], "policy_yaml": "version: 1\n",
                                         "guardrails_url": "http://172.17.0.1:8100"}}
    with pytest.raises(FabricConfigError) as caught:
        await client.start_agent_package(
            package_dir, shim_config, base_dir=hermes_shim_agent_dir,
            options={"variables": {"timeout": 300}}, environment=block,
        )
    assert caught.value.code == "sandbox_requirements_unmet"
    assert "172.17.0.1:8100" in str(caught.value)
    client.prepare_environment.assert_not_awaited()


async def test_the_runtime_reports_the_policy_digest_and_the_hook_names_the_sandbox(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    import hashlib

    client, _, runtime = sandbox_client
    block = {**ENVIRONMENT, "settings": {**ENVIRONMENT["settings"], "policy_yaml": POLICY_WITH_HOOKS,
                                         "guardrails_url": "http://172.17.0.1:8100", "sandbox_name": "rev-test"}}
    started = await client.start_agent_package(
        package_dir, shim_config, base_dir=hermes_shim_agent_dir,
        options={"variables": {"timeout": 300}}, environment=block,
    )
    assert started._sandbox_policy_source == "environment.settings.policy_yaml"
    assert started._sandbox_policy_sha256 == "sha256:" + hashlib.sha256(POLICY_WITH_HOOKS.encode()).hexdigest()
    sent = client.start_runtime_in.await_args.args[0]
    assert sent.harness.settings["nemo_guardrails"]["sandbox_name"] == "rev-test"


async def test_a_real_runtime_reports_the_policy_through_the_property(package_dir, shim_config, hermes_shim_agent_dir):
    client = Fabric()
    runtime = await client.start_agent_package(
        package_dir, shim_config, base_dir=hermes_shim_agent_dir, options={"variables": {"timeout": 300}}
    )
    try:
        assert runtime.sandbox_policy is None
        runtime._sandbox_policy_source, runtime._sandbox_policy_sha256 = "policy_file /p.yaml", "sha256:abc"
        assert runtime.sandbox_policy == {"source": "policy_file /p.yaml", "sha256": "sha256:abc"}
    finally:
        await runtime.stop()


async def test_a_caller_that_loaded_the_package_itself_starts_it_in_a_sandbox(
    sandbox_client, package_dir, shim_config, hermes_shim_agent_dir
):
    from nemo_fabric import load_agent_package

    client, handle, runtime = sandbox_client
    report = load_agent_package(package_dir, shim_config, base_dir=hermes_shim_agent_dir, variables={"timeout": 300})
    started = await client.start_runtime_in_sandbox(
        report.to_config(), report, ENVIRONMENT,
        base_dir=report.base_dir, expected_descriptor_sha256="sha256:" + "a" * 64,
    )
    assert started is runtime and started._agent_package_report is report
    assert client.start_runtime_in.await_args.kwargs["expected_descriptor_sha256"] == "sha256:" + "a" * 64
    assert started._owned_environment == (client, handle)
