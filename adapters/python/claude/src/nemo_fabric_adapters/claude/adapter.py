# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Claude Agent SDK through the Fabric adapter contract."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tomllib
import urllib.request
from urllib.parse import urlsplit
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from collections.abc import Callable
from typing import Any
from typing import get_args

from claude_agent_sdk import AgentDefinition
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk import ClaudeSDKClient
from claude_agent_sdk import ClaudeSDKError
from claude_agent_sdk import CLIConnectionError
from claude_agent_sdk import CLIJSONDecodeError
from claude_agent_sdk import CLINotFoundError
from claude_agent_sdk import ConversationResetMessage
from claude_agent_sdk import Message
from claude_agent_sdk import ProcessError
from claude_agent_sdk import TaskNotificationMessage
from claude_agent_sdk import ResultMessage
from claude_agent_sdk import HookMatcher
from claude_agent_sdk._errors import MessageParseError
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_agent_sdk.types import EffortLevel
from nemo_fabric_adapter_contract.codec import ContractValidationError
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentModelConfig
from nemo_fabric_adapter_contract.models import AgentRunError
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunResult
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import AgentUsage
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.claude import package_hooks
from nemo_fabric_adapters.claude.delegation import OTHER_DELEGATION_TOOLS
from nemo_fabric_adapters.claude.delegation import SPAWN_TOOLS
from nemo_fabric_adapters.claude.delegation import PackageDelegation
from nemo_fabric_adapters.claude.delegation import deny
from nemo_fabric_adapters.common import instructions as common_instructions
from nemo_fabric_adapters.common import health as health_transport
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common import mcp_availability
from nemo_fabric_adapters.common import relay_artifacts
from nemo_fabric_adapters.common import relay_gateway
from nemo_fabric_adapters.common.relay_http import (
    RelayHttpModelError,
    relay_http_model_config,
)
from nemo_fabric_adapters.common import relay_hooks
from nemo_fabric_adapters.common import utils as common_utils

LOGGER = logging.getLogger(__name__)

PERMISSION_MODES = {
    "default",
    "acceptEdits",
    "bypassPermissions",
    "plan",
    "dontAsk",
    "auto",
}
SETTING_SOURCES = {"user", "project", "local"}
_TRUE_VALUES = {"1", "true", "yes", "on"}
RUN_ID_HEADER = "x-nemo-run-id"
# One JSON object the Relay gateway merges into the metadata of the scope it opens for a Claude Code session,
# which a Relay plugin reads. The gateway sets session_id there itself, from Claude Code's own session header.
SESSION_METADATA_HEADER = "x-nemo-relay-session-metadata"
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}")
INHERITED_ENV_NAMES = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_WORKSPACE_ID",
    "APPDATA",
    "CLAUDE_CONFIG_DIR",
    "COMSPEC",
    # The runtime id NeMo Fabric gives the adapter host, so a hook can name the run it checks, such as in the
    # x-nemo-run-id header of a NeMo Guardrails hooks server check, for the owner of the run to stop it.
    "FABRIC_RUNTIME_ID",
    "HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LOCALAPPDATA",
    # Relay hook commands reject these when set to an empty string, and the
    # SDK can only override inherited variables, so keep the parent's values.
    "NEMO_RELAY_LOG",
    "NEMO_RELAY_LOG_CONFIG_PATH",
    "NEMO_RELAY_LOG_STDERR",
    "NEMO_RELAY_LOG_STDERR_FORMAT",
    "NO_PROXY",
    "PATH",
    "PATHEXT",
    "SHELL",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USER",
    "USERPROFILE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "http_proxy",
    "https_proxy",
    "no_proxy",
}
MCP_HEADER_ENVIRONMENT_VARIABLE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}"
    r"|\$([A-Za-z_][A-Za-z0-9_]*)"
    r"|%([A-Za-z_][A-Za-z0-9_]*)%"
)


@dataclass(frozen=True)
class ClaudeRelaySettings:
    """Relay gateway and Claude plugin settings owned by one adapter run."""

    gateway: relay_gateway.RelayGatewayLaunch
    plugin_config: dict[str, Any]
    plugin_path: Path
    # True when the setting relay_gateway_url names a gateway the place provides: the adapter then starts no gateway
    # of its own and Claude Code's model traffic goes to that URL.
    external_gateway: bool = False


@dataclass(frozen=True)
class ClaudeMcpSettings:
    """Staged MCP configuration and its process-only environment values."""

    config_path: Path
    environment: dict[str, str]


class ClaudeAdapterError(Exception):
    """Expected adapter error with a stable public code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.metadata = metadata or {}


class AdapterInputError(ClaudeAdapterError):
    """Invalid Fabric invocation input."""


class AdapterConfigError(ClaudeAdapterError):
    """Invalid Claude adapter configuration."""


class AdapterRelayError(ClaudeAdapterError):
    """NeMo Relay setup or lifecycle failure."""


def _preserve_tmp() -> bool:
    """Return True if the adapter should preserve temporary files for debugging."""
    return os.environ.get("NEMO_FABRIC_PRESERVE_TMP", "").strip() == "1"


def _string_list(value: Any, *, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{name} must be a list of non-empty strings",
        )
    return list(value)


def _positive_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterConfigError(
            "claude_invalid_configuration", f"{name} must be positive"
        )
    number = float(value)
    if number <= 0 or not math.isfinite(number):
        raise AdapterConfigError(
            "claude_invalid_configuration", f"{name} must be positive"
        )
    return number


def _runtime_context(payload: dict[str, Any]) -> RuntimeContext:
    try:
        return RuntimeContext.from_mapping(payload.get("runtime_context"))
    except ContractValidationError as error:
        raise lifecycle.LifecycleError(
            "claude_invalid_runtime_context",
            "Claude runtime context is invalid",
        ) from error


def request_prompt(request: AgentRunRequest) -> str:
    value = request.input
    if not isinstance(value, str):
        raise AdapterInputError("claude_invalid_request", "Claude input must be text")
    return value


def _settings(config: AgentConfig) -> dict[str, Any]:
    return config.harness.settings if config.harness is not None else {}


def _selected_model_config(config: AgentConfig) -> AgentModelConfig:
    model = config.models.get("default")
    if model is None and len(config.models) == 1:
        model = next(iter(config.models.values()))
    if model is None:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            "Claude requires a default model or exactly one model",
        )
    return model


def _resolve_path(base_dir: str, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path


def resolve_cwd(runtime_context: RuntimeContext, base_dir: str) -> Path:
    return _resolve_path(base_dir, runtime_context.environment.workspace or base_dir)


def selected_model(model: AgentModelConfig) -> str:
    return (
        model.model.removeprefix("anthropic/")
        if model.provider == "anthropic"
        else model.model
    )


def _anthropic_base_url(model: AgentModelConfig) -> str | None:
    if model.base_url is None:
        return None
    base_url = model.base_url.rstrip("/")
    return base_url.removesuffix("/v1") if model.provider != "anthropic" else base_url


def _model_environment(
    model: AgentModelConfig, environment: dict[str, str]
) -> dict[str, str]:
    api_key_env = model.api_key_env
    api_key = (
        environment.get(api_key_env) or os.environ.get(api_key_env)
        if api_key_env
        else None
    )
    if model.provider != "anthropic" and api_key_env is None:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            "selected model api_key_env is required for a custom "
            "Anthropic Messages-compatible provider",
        )
    if api_key_env is not None and not api_key:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{api_key_env} is required for the selected model provider",
        )
    base_url = _anthropic_base_url(model)
    if model.provider != "anthropic" and not base_url:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            "selected model base_url is required for a custom "
            "Anthropic Messages-compatible provider",
        )
    values: dict[str, str] = {}
    if api_key:
        values["ANTHROPIC_API_KEY"] = api_key
    if base_url:
        values["ANTHROPIC_BASE_URL"] = base_url
    if model.provider != "anthropic":
        values["ANTHROPIC_AUTH_TOKEN"] = ""
    return values


def _mcp_servers(config: AgentConfig) -> dict[str, Any]:
    servers = config.mcp.servers if config.mcp is not None else {}
    result: dict[str, Any] = {}
    for name, server in sorted(servers.items()):
        transport = server.transport
        url = server.url
        if transport == "stdio":
            result[name] = {
                "type": "stdio",
                "command": url,
                "args": server.args,
            }
            if env := server.env:
                result[name]["env"] = env
        elif transport in {"http", "streamable-http"}:
            result[name] = {"type": "http", "url": url}
        elif transport == "sse":
            result[name] = {"type": "sse", "url": url}
        else:
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"unsupported MCP transport: {transport}",
            )
        if headers := server.custom_headers:
            try:
                common_utils.validate_http_headers(name, headers)
                result[name]["headers"] = headers
            except ValueError as error:
                raise AdapterConfigError(
                    "claude_invalid_configuration", str(error)
                ) from error

        auth = server.authentication
        if auth is not None:
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"MCP server {name!r} {auth.type!r} authentication is not supported by Claude",
            )
    return result


# Claude Code connection states that leave a configured server unusable.
# ``pending`` servers are still connecting and ``disabled`` servers were turned
# off on purpose, so neither is reported.
# Upper bound on reading MCP status after a turn. The report is diagnostic, so a
# CLI that does not answer must not hold back an otherwise completed result.
MCP_STATUS_TIMEOUT_SECONDS = 5.0
_UNAVAILABLE_MCP_STATUSES = {
    "failed": mcp_availability.FAILED,
    "needs-auth": mcp_availability.AUTHENTICATION_REQUIRED,
}


def unavailable_mcp_servers(
    config: AgentConfig, response: Any
) -> list[dict[str, str]] | None:
    """Map a native ``get_mcp_status()`` response to the shared MCP report.

    Only servers from the Fabric configuration are reported, with their
    configured transport. Claude Code's error text is never copied, because it
    can contain URLs or headers. A malformed response returns ``None``.
    """

    if not isinstance(response, dict) or not isinstance(
        response.get("mcpServers"), list
    ):
        return None
    configured = config.mcp.servers if config.mcp is not None else {}
    unavailable = []
    for server in response["mcpServers"]:
        if not isinstance(server, dict):
            return None
        name = server.get("name")
        reason = _UNAVAILABLE_MCP_STATUSES.get(server.get("status"))
        if reason is not None and isinstance(name, str) and name in configured:
            unavailable.append(
                mcp_availability.unavailable_server(
                    name, configured[name].transport, reason
                )
            )
    return unavailable


def _stage_mcp_config(
    config: AgentConfig, runtime_context: RuntimeContext, base_dir: str
) -> ClaudeMcpSettings | None:
    # Dictionary-valued ClaudeAgentOptions.mcp_servers are JSON-serialized by
    # claude-agent-sdk into the literal `--mcp-config` command-line argument,
    # where MCP credentials can be observed by process-inspection tools. Passing
    # a Path puts only the filename in argv. We also replace each credential with
    # a generated ${VAR} reference and provide its value through the deliberately
    # scoped child environment. This extra mapping keeps credentials out of the
    # staged file if the process is terminated before runtime cleanup can remove
    # it. The file remains owner-only as defense in depth and is retained until
    # the SDK client disconnects normally.
    servers = _mcp_servers(config)
    if not servers:
        return None
    fabric_runtime_id = runtime_context.runtime_id
    environment: dict[str, str] = {}

    def project_environment_value(server_name: str, value_name: str, value: str) -> str:
        projection_key = (
            sha256(f"{fabric_runtime_id}\0{server_name}\0{value_name}".encode())
            .hexdigest()
            .upper()
        )
        projected_name = f"NEMO_FABRIC_CLAUDE_MCP_{projection_key}"
        environment[projected_name] = value
        return f"${{{projected_name}}}"

    for server_name, server in servers.items():
        raw_environment = server.get("env")
        if raw_environment is not None:
            projected_environment: dict[str, str] = {}
            for variable_name, value in sorted(raw_environment.items()):
                projected_environment[variable_name] = project_environment_value(
                    server_name, variable_name, value
                )
            server["env"] = projected_environment

        if headers := server.get("headers"):
            projected_headers: dict[str, str] = {}
            for header_name, header_value in headers.items():

                def project_header_reference(match: re.Match[str]) -> str:
                    variable_name = next(
                        group for group in match.groups() if group is not None
                    )
                    if variable_name in os.environ:
                        value = os.environ[variable_name]
                    else:
                        return match.group(0)
                    return project_environment_value(
                        server_name, f"header:{header_name}:{variable_name}", value
                    )

                projected_headers[header_name] = MCP_HEADER_ENVIRONMENT_VARIABLE.sub(
                    project_header_reference, header_value
                )
            server["headers"] = projected_headers

    config_root = (
        _artifact_root(runtime_context, base_dir)
        / ".fabric"
        / "claude"
        / "mcp"
        / fabric_runtime_id
    )
    if config_root.exists():
        shutil.rmtree(config_root)
    config_root.mkdir(parents=True, mode=0o700)
    config_root.chmod(0o700)
    config_path = config_root / "mcp.json"

    try:
        descriptor = os.open(
            config_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"mcpServers": servers}, stream, indent=2, sort_keys=True)
            stream.write("\n")
    except BaseException:
        if not _preserve_tmp():
            shutil.rmtree(config_root, ignore_errors=True)
        raise
    return ClaudeMcpSettings(config_path=config_path, environment=environment)


def _cleanup_mcp_config(config_path: Path | None) -> None:
    if config_path is None or _preserve_tmp():
        return
    try:
        shutil.rmtree(config_path.parent)
    except OSError:
        LOGGER.exception("Claude MCP runtime configuration could not be removed")


def _native_skill_paths(config: AgentConfig, base_dir: str) -> list[Path]:
    values = config.skills.paths if config.skills is not None else []
    return [_resolve_path(base_dir, value) for value in values]


def _stage_skill_plugin(
    config: AgentConfig, runtime_context: RuntimeContext, base_dir: str
) -> list[dict[str, str]]:
    skill_paths = _native_skill_paths(config, base_dir)
    if not skill_paths:
        return []

    skills: list[tuple[str, Path]] = []
    names: set[str] = set()
    for skill_path in skill_paths:
        if not skill_path.is_dir() or not (skill_path / "SKILL.md").is_file():
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"NeMo Fabric skill path must be a directory containing SKILL.md: {skill_path}",
            )
        name = skill_path.name
        if name in names:
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"NeMo Fabric skill names must be unique: {name}",
            )
        names.add(name)
        skills.append((name, skill_path))

    plugin_key = sha256(runtime_context.runtime_id.encode()).hexdigest()
    plugin_root = (
        _artifact_root(runtime_context, base_dir)
        / ".fabric"
        / "claude"
        / "plugins"
        / plugin_key
    )
    if plugin_root.exists():
        shutil.rmtree(plugin_root)
    (plugin_root / ".claude-plugin").mkdir(parents=True)
    (plugin_root / "skills").mkdir()
    (plugin_root / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(
            {
                "name": "nemo-fabric-skills",
                "description": "Skills provided by NeMo Fabric",
                "version": "1.0.0",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    for name, skill_path in skills:
        shutil.copytree(skill_path, plugin_root / "skills" / name)
    return [{"type": "local", "path": str(plugin_root)}]


_PLUGINS_KEY = "nemo_fabric.plugins.v1"


def _extension(config: AgentConfig, key: str) -> dict[str, Any]:
    value = config.extensions.get(key, {})
    if not isinstance(value, dict):
        raise AdapterConfigError(
            "claude_invalid_configuration", f"{key} must be an object"
        )
    return value


def _claude_plugin_folder(
    folder: Path,
    *,
    runtime_context: RuntimeContext,
    base_dir: str,
    where: str,
) -> Path:
    """Return a folder Claude Code reads as a plugin.

    Claude Code reads ``.claude-plugin/plugin.json``. A plugin folder that is
    laid out for it is used in place. A plugin folder with its manifest at
    ``plugin.json``, the layout of an agent package, is copied under the
    artifact root with that manifest at the place Claude Code reads. The
    package's own folder is never written to.
    """

    if not folder.is_dir():
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{where} path must be a directory containing "
            f".claude-plugin/plugin.json or plugin.json: {folder}",
        )
    if (folder / ".claude-plugin" / "plugin.json").is_file():
        return folder
    if not (folder / "plugin.json").is_file():
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{where} path must be a directory containing "
            f".claude-plugin/plugin.json or plugin.json: {folder}",
        )
    staged = (
        _artifact_root(runtime_context, base_dir)
        / ".fabric"
        / "claude"
        / "package-plugins"
        / sha256(f"{runtime_context.runtime_id}/{folder}".encode()).hexdigest()
        / folder.name
    )
    if staged.exists():
        shutil.rmtree(staged)
    shutil.copytree(folder, staged)
    (staged / ".claude-plugin").mkdir(exist_ok=True)
    shutil.copyfile(
        staged / "plugin.json", staged / ".claude-plugin" / "plugin.json"
    )
    return staged


def _package_plugins(
    config: AgentConfig, runtime_context: RuntimeContext, base_dir: str
) -> list[dict[str, str]]:
    """Return the plugin folders an agent package declares as local Claude plugins."""

    paths = _string_list(
        _extension(config, _PLUGINS_KEY).get("paths"), name=f"{_PLUGINS_KEY}.paths"
    )
    return [
        {
            "type": "local",
            "path": str(
                _claude_plugin_folder(
                    _resolve_path(base_dir, value),
                    runtime_context=runtime_context,
                    base_dir=base_dir,
                    where=_PLUGINS_KEY,
                )
            ),
        }
        for value in paths
    ]


def _stage_relay_plugin(
    plugin_path: Path, executable: Path, session_metadata: dict[str, str] | None = None
) -> None:
    if plugin_path.exists():
        shutil.rmtree(plugin_path)
    (plugin_path / ".claude-plugin").mkdir(parents=True)
    (plugin_path / "hooks").mkdir()
    (plugin_path / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(
            {
                "name": "nemo-fabric-relay",
                "description": "NeMo Relay hooks managed by NeMo Fabric",
                "version": "1.0.0",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_path / "hooks" / "hooks.json").write_text(
        json.dumps(
            relay_hooks.render_relay_hooks("claude", executable, session_metadata),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def external_relay_gateway_url(settings: dict[str, Any]) -> str | None:
    """The gateway URL the place provides, from ``relay_gateway_url``, or None to start one as a child of this adapter."""

    value = settings.get("relay_gateway_url")
    if value is None:
        return None
    parsed = urlsplit(value) if isinstance(value, str) else None
    if (
        parsed is None
        or parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(ord(ch) <= 32 or ord(ch) == 127 for ch in value)
    ):
        raise AdapterConfigError(
            "claude_invalid_configuration",
            "relay_gateway_url must be an http or https URL with a host and no credentials, query or fragment",
        )
    return value.rstrip("/")


def prepare_claude_relay(
    agent_name: str,
    model: AgentModelConfig,
    runtime_context: RuntimeContext,
    base_dir: str,
    *,
    settings: dict[str, Any] | None = None,
) -> ClaudeRelaySettings | None:
    """Generate Relay gateway and Claude hook configuration."""

    if runtime_context.telemetry is None or not runtime_context.telemetry.relay_enabled:
        return None
    command = os.environ.get("FABRIC_TEST_NEMO_RELAY_COMMAND", "nemo-relay")
    external_url = external_relay_gateway_url(settings or {})
    if external_url is None:
        try:
            executable = relay_gateway.resolve_relay_command(
                Path(base_dir).resolve(),
                command,
            )
        except FileNotFoundError as error:
            raise AdapterRelayError(
                "claude_relay_unavailable",
                "NeMo Relay CLI executable was not found",
            ) from error
    else:
        # A gateway the place provides needs no Relay CLI in this environment: this adapter starts nothing and stages
        # no hook plugin, so the CLI's path and version are not used.
        executable = Path(command)

    try:
        http_config = (
            relay_http_model_config(settings or {}, relay_gateway.relay_cli_contract(executable))
            if external_url is None
            else {}
        )
        plugin_config = common_utils.load_relay_plugin_config(
            {
                "agent_name": agent_name,
                "base_dir": base_dir,
                "config": {"models": {"default": model.to_mapping()}},
                "runtime_context": runtime_context.to_mapping(),
            }
        )
        config_path, plugin_config_path = common_utils.write_relay_configs(
            relay_config={"agents": {"claude": {"command": "claude"}}, **http_config},
            plugin_config=plugin_config,
        )
    except RelayHttpModelError as error:
        raise AdapterRelayError(
            "claude_relay_invalid_http_model_hosts", str(error)
        ) from error
    except (
        OSError,
        RuntimeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise AdapterRelayError(
            "claude_relay_configuration_failed",
            "NeMo Relay runtime configuration is unavailable",
        ) from error
    if config_path is None or plugin_config_path is None:
        raise AdapterRelayError(
            "claude_relay_configuration_failed",
            "NeMo Relay runtime configuration is unavailable",
        )

    if external_url is None:
        port = relay_gateway.find_available_tcp_port()
        gateway_bind = f"127.0.0.1:{port}"
        gateway_url = f"http://{gateway_bind}"
    else:
        gateway_bind, gateway_url = "", external_url
    gateway = relay_gateway.RelayGatewayLaunch(
        executable=executable,
        config_path=config_path,
        bind=gateway_bind,
        url=gateway_url,
        log_path=config_path.parent / "gateway.log",
        anthropic_base_url=_anthropic_base_url(model),
    )
    plugin_path = config_path.parent / "claude-plugin"
    try:
        # The hook plugin's commands trust the gateway this adapter started, and refuse a tool call when they cannot
        # establish that trust with another one, so a gateway the place provides gets no hook plugin.
        if external_url is None:
            # The hook subprocess never sees ANTHROPIC_CUSTOM_HEADERS, so the run id goes on its command line;
            # the gateway sets session_id itself from Claude Code's session.
            run_id = getattr(runtime_context, "runtime_id", None)
            _stage_relay_plugin(
                plugin_path,
                executable,
                {"run_id": run_id}
                if isinstance(run_id, str) and RUN_ID_PATTERN.fullmatch(run_id)
                else None,
            )
    except OSError as error:
        if not _preserve_tmp():
            shutil.rmtree(plugin_path, ignore_errors=True)
        raise AdapterRelayError(
            "claude_relay_configuration_failed",
            "Claude Relay hook configuration could not be generated",
        ) from error
    return ClaudeRelaySettings(
        gateway=gateway,
        plugin_config=plugin_config,
        plugin_path=plugin_path,
        external_gateway=external_url is not None,
    )


def discard_stderr(_: str) -> None:
    """Consume Claude Code stderr without exposing it through Fabric artifacts."""


class _StartupDiagnostics:
    """Project native stderr onto fixed safe reasons, never arbitrary text.

    A denylist cannot reliably scrub credentials, prompts, or environment
    dumps from unknown CLI output. Retain only recognized reason summaries.
    Memory is bounded by the fixed reason catalog, independent of stream size.
    """

    _REASONS = (
        (
            re.compile(
                r"--dangerously-skip-permissions cannot be used with root/sudo"
                r" privileges",
                re.IGNORECASE,
            ),
            "Claude Code rejects --dangerously-skip-permissions with root/sudo privileges.",
        ),
        (
            re.compile(
                r"invalid model|model[^\n]{0,160}(?:not found|does not exist|"
                r"not available|not supported)|unsupported model",
                re.IGNORECASE,
            ),
            "Claude rejected the configured model; verify the model ID and provider access.",
        ),
        (
            re.compile(
                r"(?:invalid|unsupported)[^\n]{0,80}(?:reasoning )?effort|"
                r"(?:reasoning )?effort[^\n]{0,80}(?:invalid|not supported)",
                re.IGNORECASE,
            ),
            "Claude rejected reasoning effort; verify reasoning_effort for the selected model.",
        ),
    )

    def __init__(self) -> None:
        self._active = True
        self._received = False
        self._reasons: set[int] = set()

    def capture(self, line: str) -> None:
        if not self._active or not line:
            return
        self._received = True
        # The SDK supplies lines. Bound scanning work and temporary copies for
        # oversized lines as well as retained state; never retain native text.
        line = line[:8192]
        for index, (pattern, _) in enumerate(self._REASONS):
            if pattern.search(line):
                self._reasons.add(index)

    def metadata(self) -> dict[str, Any]:
        if not self._received:
            return {}
        reasons = [self._REASONS[index][1] for index in sorted(self._reasons)]
        return {
            "startup_diagnostics": reasons
            or [
                "Claude emitted startup stderr; unrecognized text omitted to protect sensitive data."
            ]
        }

    def close(self) -> None:
        self._active = False
        self._reasons.clear()
        self._received = False


def tool_policy_hooks(config: AgentConfig) -> dict[str, list[HookMatcher]] | None:
    """Enforce the normalized tool policy across built-in, MCP, and plugin tools."""

    enabled = config.tools.enabled if config.tools is not None else None
    blocked = set(config.tools.blocked if config.tools is not None else [])
    if enabled is None and not blocked:
        return None
    enabled_set = None if enabled is None else set(enabled)

    async def enforce_policy(
        hook_input: dict[str, Any],
        _tool_use_id: str | None,
        _context: dict[str, Any],
    ) -> dict[str, Any]:
        tool_name = str(hook_input.get("tool_name") or "")
        is_blocked = tool_name in blocked or (
            enabled_set is not None and tool_name not in enabled_set
        )
        if not is_blocked:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    f"Tool '{tool_name}' is blocked by the configured tools policy."
                ),
            }
        }

    return {"PreToolUse": [HookMatcher(hooks=[enforce_policy])]}


# The headers a NeMo Guardrails hooks server reads to name the run and the agent of a tool call.
_GUARDRAILS_RUN_HEADER = "x-nemo-run-id"
_GUARDRAILS_AGENT_NAME_HEADER = "x-nemo-agent-name"
_GUARDRAILS_AGENT_DIGEST_HEADER = "x-nemo-agent-digest"
_GUARDRAILS_TIMEOUT_SECONDS = 30.0
# The Claude Code switch for traffic that is not the turn itself, such as the request that names a session.
_NONESSENTIAL_TRAFFIC = "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"


def _take_hook_bearer(config: AgentConfig, runtime: RuntimeContext) -> str | None:
    """Consume this isolated adapter host's credential before it starts any subprocess."""
    settings = _settings(config).get("nemo_guardrails") or {}
    name = settings.get("api_key_env")
    if not name:
        return None
    if name in INHERITED_ENV_NAMES or name == _selected_model_config(config).api_key_env:
        raise AdapterConfigError("claude_invalid_configuration", "NeMo Guardrails needs a dedicated API key variable")
    url = urlsplit(settings["url"])
    if url.scheme != "https" and url.hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise AdapterConfigError("claude_invalid_configuration", "Authenticated NeMo Guardrails requires HTTPS or loopback")
    # The SDK checks the CLI version with the ambient environment and then
    # launches the interactive CLI separately. Neither may inherit this key.
    ambient = os.environ.pop(name, None)
    token = runtime.environment.env.get(name) or ambient
    if not token or any(character in token for character in "\r\n"):
        raise AdapterConfigError("claude_invalid_configuration", f"{name} must contain a valid NeMo Guardrails bearer")
    return token


def _guardrails_request(endpoint: str, body: bytes, headers: dict[str, str], bearer: str | None):
    request = urllib.request.Request(endpoint, body, headers)
    if bearer:
        request.add_unredirected_header("Authorization", f"Bearer {bearer}")
    return request


def guardrails_hooks(config: AgentConfig, bearer: str | None = None) -> dict[str, list[HookMatcher]] | None:
    """Ask a NeMo Guardrails hooks server about every tool call, with the run and the agent named.

    The ``nemo_guardrails`` setting names the server's ``url``; ``agent_name``
    and ``agent_digest`` name the agent, and ``start_agent_package`` fills them
    from the package. The PreToolUse hook posts the call to the server's
    Claude Code path with the ``x-nemo-run-id`` header (this runtime's id), and
    the agent's name and digest, and hands the server's answer to Claude Code:
    a deny blocks the call, and ``continue`` false ends the run. A server that
    does not answer denies the call."""

    setting = _settings(config).get("nemo_guardrails")
    if not setting:
        return None
    endpoint = str(setting["url"]).rstrip("/") + "/v1/hooks/claude-code"
    timeout = float(setting.get("timeout_seconds", _GUARDRAILS_TIMEOUT_SECONDS))
    headers = {"content-type": "application/json"}
    if setting.get("agent_name"):
        headers[_GUARDRAILS_AGENT_NAME_HEADER] = str(setting["agent_name"])
    if setting.get("agent_digest"):
        headers[_GUARDRAILS_AGENT_DIGEST_HEADER] = str(setting["agent_digest"])
    run_id = os.environ.get("FABRIC_RUNTIME_ID")
    if run_id:
        headers[_GUARDRAILS_RUN_HEADER] = run_id

    members = _extension(config, _AGENTS_KEY)

    def post(body: bytes, agent_name: str | None = None) -> dict[str, Any]:
        identity = {**headers, _GUARDRAILS_AGENT_NAME_HEADER: agent_name} if agent_name else headers
        request = _guardrails_request(endpoint, body, identity, bearer)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")

    async def ask_guardrails(
        hook_input: dict[str, Any],
        tool_use_id: str | None,
        _context: dict[str, Any],
    ) -> dict[str, Any]:
        body = {
            **hook_input,
            "hook_event_name": "PreToolUse",
            "tool_use_id": hook_input.get("tool_use_id") or tool_use_id or "",
        }
        member = None
        if hook_input.get("agent_id") and members:
            member = hook_input.get("agent_type")
            if not member or member not in members:
                return deny("The calling subagent is missing from the loaded package")
        try:
            answer = await asyncio.to_thread(post, json.dumps(body).encode(), member)
        except (OSError, ValueError) as error:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": (
                        f"NeMo Guardrails at {endpoint} did not answer: {error}"
                    ),
                }
            }
        if not isinstance(answer, dict):
            return deny("NeMo Guardrails returned an invalid tool decision")
        # The SDK names `continue` as `continue_`, a word Python reserves.
        if "continue" in answer:
            answer["continue_"] = answer.pop("continue")
        return answer

    async def ask_about_prompt(
        hook_input: dict[str, Any],
        _tool_use_id: str | None,
        _context: dict[str, Any],
    ) -> dict[str, Any]:
        # The prompt goes to the same path before the model sees it; the server's input rails decide it.
        body = {**hook_input, "hook_event_name": "UserPromptSubmit"}
        try:
            answer = await asyncio.to_thread(post, json.dumps(body).encode())
        except (OSError, ValueError) as error:
            return {
                "decision": "block",
                "reason": f"NeMo Guardrails at {endpoint} did not answer: {error}",
            }
        if not isinstance(answer, dict):
            return {"decision": "block", "reason": "Invalid NeMo Guardrails decision"}
        return answer

    return {
        "PreToolUse": [HookMatcher(hooks=[ask_guardrails])],
        "UserPromptSubmit": [HookMatcher(hooks=[ask_about_prompt])],
    }


def guardrails_model_name(model: AgentModelConfig) -> str:
    """The model as the start facts name it: `<provider>::<model>`."""
    prefix = f"{model.provider}::"
    return model.model if model.model.startswith(prefix) else prefix + model.model


def guardrails_model_check(config: AgentConfig, bearer: str | None = None) -> Callable[[], str | None] | None:
    """Ask a NeMo Guardrails hooks server whether this run may call its model.

    With the ``nemo_guardrails`` setting, each invocation first posts the
    model it is about to run to the server's ``/v1/hooks/model-call``, with
    the run and the agent named. The answer is decided by the same rules that
    decided the start. The check returns ``None`` on an allow, and the reason
    otherwise; a server that does not answer refuses the model too.

    It sees the model this adapter configures for each invocation. A model
    Claude Code picks for its own background work is not asked about."""

    setting = _settings(config).get("nemo_guardrails")
    if not setting:
        return None
    endpoint = str(setting["url"]).rstrip("/") + "/v1/hooks/model-call"
    timeout = float(setting.get("timeout_seconds", _GUARDRAILS_TIMEOUT_SECONDS))
    model = guardrails_model_name(_selected_model_config(config))
    body = {
        "hook_event_name": "ModelCall",
        "agent_name": setting.get("agent_name") or "unnamed-agent",
        "model": model,
    }
    if setting.get("agent_digest"):
        body["agent_digest"] = str(setting["agent_digest"])
    headers = {"content-type": "application/json"}
    run_id = os.environ.get("FABRIC_RUNTIME_ID")
    if run_id:
        headers[_GUARDRAILS_RUN_HEADER] = run_id

    def check() -> str | None:
        request = _guardrails_request(endpoint, json.dumps(body).encode(), headers, bearer)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                answer = json.loads(response.read() or b"{}")
        except (OSError, ValueError) as error:
            return f"NeMo Guardrails at {endpoint} did not answer about the model {model}: {error}"
        if isinstance(answer, dict) and answer.get("decision") == "allow":
            return None
        reason = answer.get("reason") if isinstance(answer, dict) else None
        return f"NeMo Guardrails refused the model {model}: {reason or 'no reason given'}"

    return check


_HOOKS_KEY = "nemo_fabric.hooks.v1"


def _hooks(
    config: AgentConfig, runtime_context: RuntimeContext, base_dir: str, bearer: str | None = None
) -> dict[str, list[HookMatcher]] | None:
    """Join the tools policy hook with the hooks an agent package declares."""

    hooks = tool_policy_hooks(config) or {}
    for event, matchers in (guardrails_hooks(config, bearer) or {}).items():
        hooks.setdefault(event, []).extend(matchers)
    try:
        declared = package_hooks.package_hook_matchers(
            _extension(config, _HOOKS_KEY).get("entries", []),
            base_dir=base_dir,
            data_root=_artifact_root(runtime_context, base_dir)
            / ".fabric"
            / "claude"
            / "hooks",
        )
    except ValueError as error:
        raise AdapterConfigError("claude_invalid_configuration", str(error)) from error
    for event, matchers in declared.items():
        hooks.setdefault(event, []).extend(matchers)
    return hooks or None


_AGENTS_KEY = "nemo_fabric.agents.v1"


# The built-in tools a package names, by the portable name, and Claude's name.
_BUILTIN_TOOLS = {
    "read_file": "Read",
    "write_file": "Write",
    "edit_file": "Edit",
    "grep": "Grep",
    "glob": "Glob",
    "shell": "Bash",
    "web_fetch": "WebFetch",
    "web_search": "WebSearch",
}


def _claude_tools(names: list[str], *, where: str) -> list[str]:
    unknown = [name for name in names if name not in _BUILTIN_TOOLS]
    if unknown:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{where}.tools names a built-in tool Claude has no name for: "
            + ", ".join(unknown),
        )
    return [_BUILTIN_TOOLS[name] for name in names]


def _folder_paths(
    entry: dict[str, Any], member: str, *, where: str, base_dir: str
) -> list[Path]:
    """Return the folders an agent entry lists under ``member``, as paths."""

    held = entry.get(member)
    if held is None:
        return []
    paths = held.get("paths") if isinstance(held, dict) else None
    return [
        _resolve_path(base_dir, value)
        for value in _string_list(paths, name=f"{where}.{member}.paths")
    ]


def _plugin_manifest_name(folder: Path) -> str:
    try:
        manifest = json.loads(
            (folder / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        name = manifest["name"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"a called agent's plugin needs .claude-plugin/plugin.json with a name: {folder}",
        ) from error
    if not isinstance(name, str) or not name:
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"a called agent's plugin needs a name in plugin.json: {folder}",
        )
    return name


def _skill_names_in_plugin(folder: Path, plugin: str) -> list[str]:
    skills = folder / "skills"
    if not skills.is_dir():
        return []
    return [
        f"{plugin}:{child.name}"
        for child in sorted(skills.iterdir())
        if (child / "SKILL.md").is_file()
    ]


def _stage_agent_skills(
    agent: str,
    folders: list[Path],
    runtime_context: RuntimeContext,
    base_dir: str,
) -> tuple[dict[str, str], list[str]]:
    """Copy a called agent's skill folders into a plugin of its own.

    Returns the plugin entry for the session and the skill names the subagent
    lists. Claude Code gives a subagent the skills it names, so the skills of
    one called agent are not listed on another.
    """

    plugin = f"nemo-fabric-agent-{agent}"
    root = (
        _artifact_root(runtime_context, base_dir)
        / ".fabric"
        / "claude"
        / "agent-skills"
        / sha256(f"{runtime_context.runtime_id}/{agent}".encode()).hexdigest()
    )
    if root.exists():
        shutil.rmtree(root)
    (root / ".claude-plugin").mkdir(parents=True)
    (root / "skills").mkdir()
    (root / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(
            {
                "name": plugin,
                "description": f"Skills of the called agent {agent}",
                "version": "1.0.0",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    names: list[str] = []
    for folder in folders:
        if not folder.is_dir() or not (folder / "SKILL.md").is_file():
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"a called agent's skill path must be a directory containing SKILL.md: {folder}",
            )
        if folder.name in {name.split(":", 1)[1] for name in names}:
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"the skills of called agent {agent} must have unique names: {folder.name}",
            )
        shutil.copytree(folder, root / "skills" / folder.name)
        names.append(f"{plugin}:{folder.name}")
    return {"type": "local", "path": str(root)}, names


def _package_agents(
    config: AgentConfig,
    runtime_context: RuntimeContext,
    base_dir: str,
) -> tuple[dict[str, AgentDefinition] | None, list[dict[str, str]]]:
    """Return the called agents an agent package declares as Claude subagents.

    Also returns the plugins the session has to load for them: a subagent
    names the skills it uses, and Claude Code loads a skill from a plugin of
    the session. The model is not passed: a subagent runs on the model of the
    session unless it names one, and the loader reports the model a package
    names for it as not used.
    """

    agents: dict[str, AgentDefinition] = {}
    plugins: list[dict[str, str]] = []
    for name, entry in _extension(config, _AGENTS_KEY).items():
        if not name:
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"{_AGENTS_KEY} has a called agent without a name",
            )
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(member), str) or not entry[member]
            for member in ("description", "instructions")
        ):
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"{_AGENTS_KEY}.{name} needs a description and instructions",
            )
        max_turns = entry.get("max_turns")
        if max_turns is not None and (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, (int, float))
            or max_turns < 1
            or max_turns % 1
        ):
            raise AdapterConfigError(
                "claude_invalid_configuration",
                f"{_AGENTS_KEY}.{name}.max_turns must be a whole number of at least 1",
            )
        where = f"{_AGENTS_KEY}.{name}"
        tools = entry.get("tools")
        if tools is not None:
            tools = _claude_tools(
                _string_list(tools, name=f"{where}.tools"), where=where
            )
        skills: list[str] = []
        skill_folders = _folder_paths(entry, "skills", where=where, base_dir=base_dir)
        if skill_folders:
            plugin, staged = _stage_agent_skills(
                name, skill_folders, runtime_context, base_dir
            )
            plugins.append(plugin)
            skills.extend(staged)
        for value in _folder_paths(
            entry, "plugins", where=where, base_dir=base_dir
        ):
            folder = _claude_plugin_folder(
                value,
                runtime_context=runtime_context,
                base_dir=base_dir,
                where=f"a called agent's plugin ({where})",
            )
            manifest = _plugin_manifest_name(folder)
            plugins.append({"type": "local", "path": str(folder)})
            skills.extend(_skill_names_in_plugin(folder, manifest))
        agents[name] = AgentDefinition(
            description=entry["description"],
            prompt=entry["instructions"],
            tools=tools,
            disallowedTools=list(SPAWN_TOOLS + OTHER_DELEGATION_TOOLS) if entry.get("max_depth") == 0 else None,
            skills=skills or None,
            maxTurns=None if max_turns is None else int(max_turns),
        )
    return agents or None, plugins


def build_options(
    config: AgentConfig,
    runtime_context: RuntimeContext,
    base_dir: str,
    *,
    relay: ClaudeRelaySettings | None = None,
    hook_bearer: str | None = None,
) -> ClaudeAgentOptions:
    settings = _settings(config)
    model = _selected_model_config(config)
    effort: EffortLevel | None = settings.get("reasoning_effort")
    if "reasoning_effort" in settings and effort not in get_args(EffortLevel):
        raise AdapterConfigError(
            "claude_invalid_configuration", "reasoning_effort is invalid"
        )
    permission_mode = settings.get("permission_mode")
    if permission_mode is not None and permission_mode not in PERMISSION_MODES:
        raise AdapterConfigError(
            "claude_invalid_configuration", "permission_mode is invalid"
        )
    max_turns = config.runtime.max_turns if config.runtime is not None else None
    max_budget = settings.get("max_budget_usd")
    if max_budget is not None:
        max_budget = _positive_number(max_budget, name="max_budget_usd")
    sources = settings.get("setting_sources", [])
    sources = _string_list(sources, name="setting_sources")
    if any(source not in SETTING_SOURCES for source in sources):
        raise AdapterConfigError(
            "claude_invalid_configuration", "setting_sources is invalid"
        )
    cli_path = os.environ.get("FABRIC_TEST_CLAUDE_CLI_PATH")

    instruction = common_instructions.system_instruction(
        config,
        adapter="Claude",
        supported_modes={"replace", "append"},
    )
    system_prompt: Any = None
    if instruction is not None:
        system_prompt = (
            instruction.content
            if instruction.mode == "replace"
            else {
                "type": "preset",
                "preset": "claude_code",
                "append": instruction.content,
            }
        )
    enabled_tools = config.tools.enabled if config.tools is not None else None
    allowed_tools = (
        enabled_tools
        if permission_mode == "dontAsk" and enabled_tools is not None
        else []
    )
    package_plugins = _package_plugins(config, runtime_context, base_dir)
    agents, agent_plugins = _package_agents(config, runtime_context, base_dir)
    hooks = _hooks(config, runtime_context, base_dir, hook_bearer)
    plugins = _stage_skill_plugin(config, runtime_context, base_dir)
    has_skill_plugin = bool(plugins)
    if relay is not None and not relay.external_gateway:
        plugins.append({"type": "local", "path": str(relay.plugin_path)})
    plugins.extend(package_plugins)
    plugins.extend(agent_plugins)

    environment = child_environment(
        model,
        runtime_context,
        relay_gateway_url=relay.gateway.url if relay is not None else None,
    )
    mcp = _stage_mcp_config(config, runtime_context, base_dir)
    if mcp is not None:
        environment.update(mcp.environment)
    if guardrails := settings.get("nemo_guardrails"):
        if name := guardrails.get("api_key_env"):
            if not hook_bearer:
                raise AdapterConfigError("claude_invalid_configuration", "Missing NeMo Guardrails bearer")
            environment[name] = ""
        # Claude Code sends a prompt to the model on its own for work such as naming the session, apart from the
        # turn and before any hook. With NeMo Guardrails checking prompts, that traffic is off, so a prompt the
        # checks block reaches the model by no other way.
        environment[_NONESSENTIAL_TRAFFIC] = "1"
    try:
        return ClaudeAgentOptions(
            cwd=resolve_cwd(runtime_context, base_dir),
            model=selected_model(model),
            system_prompt=system_prompt,
            tools=enabled_tools,
            allowed_tools=allowed_tools,
            disallowed_tools=config.tools.blocked if config.tools is not None else [],
            hooks=hooks,
            agents=agents,
            permission_mode=permission_mode,
            max_turns=max_turns,
            max_budget_usd=max_budget,
            max_buffer_size=settings.get("max_buffer_size"),
            effort=effort,
            setting_sources=sources,
            cli_path=_resolve_path(base_dir, cli_path) if cli_path else None,
            mcp_servers=mcp.config_path if mcp is not None else {},
            strict_mcp_config=True,
            # A package plugin can carry skills, like the staged skills plugin.
            skills="all" if has_skill_plugin or package_plugins or agent_plugins else None,
            plugins=plugins,
            env=environment,
            stderr=discard_stderr,
        )
    except BaseException:
        _cleanup_mcp_config(mcp.config_path if mcp is not None else None)
        raise


def _remaining_timeout(deadline: float) -> float:
    return max(0.0, deadline - asyncio.get_running_loop().time())


def _artifact_root(runtime_context: RuntimeContext, base_dir: str) -> Path:
    root = runtime_context.artifacts.root
    if root:
        return Path(root)
    return Path(base_dir) / "artifacts" / "claude"


def _json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise AdapterConfigError(
        "claude_invalid_configuration", "Claude message is not JSON-safe"
    )


def normalize_message(message: Message) -> dict[str, Any]:
    return {"type": type(message).__name__, "message": _json_safe(message)}


def _result_failed(result: ResultMessage) -> bool:
    return bool(result.is_error) or (
        isinstance(result.subtype, str) and result.subtype.startswith("error_")
    )


def normalize_result(messages: list[Message], result: ResultMessage) -> dict[str, Any]:
    failed = _result_failed(result)
    error = None
    if failed:
        metadata = {"subtype": result.subtype}
        if result.api_error_status is not None:
            metadata["api_error_status"] = result.api_error_status
        error = {
            "code": "claude_result_failed",
            "message": "Claude returned an error result",
            "retryable": False,
            "metadata": metadata,
        }
    return {
        "harness": "claude",
        "adapter": "sdk",
        "response": result.result,
        "session_id": result.session_id,
        "usage": _json_safe(result.usage or {}),
        "model_usage": _json_safe(result.model_usage or {}),
        "cost_usd": result.total_cost_usd,
        "duration_ms": result.duration_ms,
        "duration_api_ms": result.duration_api_ms,
        "num_turns": result.num_turns,
        "stop_reason": result.stop_reason,
        "subtype": result.subtype,
        "completed": not failed,
        "failed": failed,
        "error": error,
        "events": [normalize_message(message) for message in messages],
    }


def _failure(code: str, message: str, **metadata: Any) -> dict[str, Any]:
    error = {"code": code, "message": message, "retryable": False}
    if metadata:
        error["metadata"] = metadata
    return {
        "harness": "claude",
        "adapter": "sdk",
        "response": None,
        "completed": False,
        "failed": True,
        "error": error,
        "events": [],
    }


def adapter_failure(error: ClaudeAdapterError) -> dict[str, Any]:
    return _failure(error.code, error.message, **error.metadata)


def sdk_failure(error: BaseException) -> dict[str, Any]:
    if isinstance(error, TimeoutError):
        # Only Fabric's invocation deadline is reported as `timeout`.
        return _failure("claude_timed_out", "Claude SDK request timed out")
    if isinstance(error, CLINotFoundError):
        return _failure("claude_cli_not_found", "Claude Code executable was not found")
    if isinstance(error, CLIConnectionError):
        return _failure("claude_connection_failed", "Claude Code connection failed")
    if isinstance(error, ProcessError):
        return _failure(
            "claude_process_failed",
            "Claude Code process failed",
            exit_code=error.exit_code,
        )
    if isinstance(error, CLIJSONDecodeError):
        return _failure("claude_invalid_json", "Claude Code returned invalid JSON")
    if isinstance(error, MessageParseError):
        return _failure("claude_message_parse_failed", "Claude message parsing failed")
    return _failure("claude_failed", "Claude invocation failed")


_DETAILED_TOKEN_USAGE_KEY = "nemo_fabric.detailed_token_usage.v1"
# Claude Code's result usage keys and the detailed input counters they fill.
# Anthropic's input_tokens excludes cache reads and cache writes, and its
# output_tokens includes thinking, which Anthropic bills as output.
_DETAILED_INPUT_COUNTERS = {
    "input_tokens": "input_tokens",
    "cache_read_input_tokens": "cached_input_tokens",
    "cache_creation_input_tokens": "cache_write_input_tokens",
}


def _token_counter(value: Any) -> int | None:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= (1 << 64) - 1
    ):
        return value
    return None


def _detailed_token_usage(usage: dict[str, Any]) -> dict[str, int | bool]:
    """Return Claude Code's counters plus the inclusion flags Anthropic fixes.

    Any detailed input field makes consumers such as Harbor accounting read
    input and cache from this object rather than the top-level counters or a
    trajectory, so the input counters are reported only when input and both
    cache parts are known. ``output_tokens_include_reasoning`` keeps the
    inclusive output total equal to ``output_tokens``; without it, those
    consumers would read output as unknown.
    """
    counters: dict[str, int | bool] = {}
    inputs = {
        counter: value
        for key, counter in _DETAILED_INPUT_COUNTERS.items()
        if (value := _token_counter(usage.get(key))) is not None
    }
    if len(inputs) == len(_DETAILED_INPUT_COUNTERS):
        counters.update(inputs)
        counters["input_tokens_include_cache"] = False
    output_tokens = _token_counter(usage.get("output_tokens"))
    if output_tokens is not None:
        counters["output_tokens"] = output_tokens
        counters["output_tokens_include_reasoning"] = True
    return counters


def _agent_run_result(output: dict[str, Any]) -> AgentRunResult:
    normalized = dict(output)
    failed = bool(normalized.pop("failed", False))
    reported_error = normalized.pop("error", None)
    error = None
    if failed:
        reported = reported_error if isinstance(reported_error, dict) else {}
        metadata = reported.get("metadata")
        error = AgentRunError(
            code=str(reported.get("code") or "claude_failed"),
            message=str(reported.get("message") or "Claude invocation failed"),
            retryable=bool(reported.get("retryable", False)),
            extensions=metadata if isinstance(metadata, dict) else {},
        )
    raw_usage = normalized.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    tokens = {
        name: value
        for name in ("input_tokens", "output_tokens", "total_tokens")
        if (value := _token_counter(usage.get(name))) is not None
    }
    cost = normalized.get("cost_usd")
    if (
        not isinstance(cost, (int, float))
        or isinstance(cost, bool)
        or not math.isfinite(cost)
        or cost < 0
    ):
        cost = None
        if "cost_usd" in normalized:
            normalized["cost_usd"] = None
    detailed = _detailed_token_usage(usage)
    extensions = {_DETAILED_TOKEN_USAGE_KEY: detailed} if detailed else {}
    agent_usage = (
        AgentUsage(**tokens, cost_usd=cost, extensions=extensions)
        if tokens or cost is not None or detailed
        else None
    )
    return AgentRunResult(
        status=AgentRunStatus.FAILED if failed else AgentRunStatus.SUCCEEDED,
        output=normalized,
        error=error,
        usage=agent_usage,
    )


def child_environment(
    model: AgentModelConfig,
    runtime_context: RuntimeContext,
    *,
    relay_gateway_url: str | None = None,
) -> dict[str, str]:
    values = {name: "" for name in os.environ}
    values.update(
        {name: os.environ[name] for name in INHERITED_ENV_NAMES if name in os.environ}
    )
    api_key_env = model.api_key_env
    if api_key_env is not None and api_key_env in os.environ:
        values[api_key_env] = os.environ[api_key_env]
    configured = runtime_context.environment.env
    values.update(configured)
    model_environment = _model_environment(model, values)
    conflicts = sorted(
        name
        for name, value in model_environment.items()
        if name in configured and configured[name] != value
    )
    if conflicts:
        fields = ", ".join(f"environment.env.{name}" for name in conflicts)
        raise AdapterConfigError(
            "claude_invalid_configuration",
            f"{fields} conflicts with the selected model configuration; "
            "configure model credentials and endpoints through models.<role>, "
            "or remove the duplicate environment.env values",
        )
    values.update(model_environment)
    if relay_gateway_url is not None:
        values["NEMO_RELAY_GATEWAY_URL"] = relay_gateway_url
        if values.get("CLAUDE_CODE_USE_BEDROCK", "").strip().lower() in _TRUE_VALUES:
            # In Bedrock mode Claude Code sends Bedrock's own requests (POST /model/<id>/invoke-with-response-stream)
            # to ANTHROPIC_BEDROCK_BASE_URL and signs them itself. With the gateway named there and the signing
            # skipped, every model request passes through the gateway, which authenticates to Bedrock with the
            # process's own credentials. ANTHROPIC_BASE_URL is not used in this mode.
            values["ANTHROPIC_BEDROCK_BASE_URL"] = relay_gateway_url
            values["CLAUDE_CODE_SKIP_BEDROCK_AUTH"] = "1"
        else:
            values["ANTHROPIC_BASE_URL"] = relay_gateway_url
        # Claude Code sends these headers on every model request, Bedrock or not. The run id lets the gateway's
        # checks name the run; it labels the request and is not a credential, so the gateway takes the agent's
        # name and digest from its own start-up configuration, never from a header the agent's side sends.
        run_id = getattr(runtime_context, "runtime_id", None)
        if isinstance(run_id, str) and RUN_ID_PATTERN.fullmatch(run_id):
            metadata = json.dumps({"run_id": run_id}, separators=(",", ":"))
            lines = [f"{RUN_ID_HEADER}: {run_id}", f"{SESSION_METADATA_HEADER}: {metadata}"]
            existing = values.get("ANTHROPIC_CUSTOM_HEADERS", "")
            values["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join([existing, *lines] if existing else lines)
    return values


def _relay_output(
    output: dict[str, Any],
    relay: ClaudeRelaySettings,
    *,
    artifacts: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    output["relay_runtime"] = {
        "enabled": True,
        "emitter": "claude-agent-sdk/nemo-relay",
        "config_path": os.environ.get("FABRIC_RELAY_CONFIG_PATH"),
        "gateway_config_path": str(relay.gateway.config_path),
        "gateway_url": relay.gateway.url,
        "gateway_mode": "external" if relay.external_gateway else "child",
        "gateway_log_path": str(relay.gateway.log_path),
    }
    output["relay_artifacts"] = (
        common_utils.collect_relay_artifacts(relay.plugin_config)
        if artifacts is None
        else artifacts
    )
    return output


def _dynamic_plugin_ids(plugin_config: dict[str, Any]) -> list[str]:
    """The ids of the dynamic plugins the run's Relay plugin config names, read from their manifests."""

    plugins = plugin_config.get("plugins")
    records = plugins.get("dynamic") if isinstance(plugins, dict) else None
    ids: list[str] = []
    for record in records if isinstance(records, list) else []:
        manifest = record.get("manifest") if isinstance(record, dict) else None
        try:
            with open(manifest, "rb") as stream:
                plugin_id = tomllib.load(stream)["plugin"]["id"]
        except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as error:
            raise AdapterRelayError(
                "claude_relay_plugin_enable_failed",
                "A Relay dynamic plugin's manifest could not be read",
            ) from error
        if not isinstance(plugin_id, str) or not plugin_id:
            raise AdapterRelayError(
                "claude_relay_plugin_enable_failed",
                "A Relay dynamic plugin's manifest names no plugin id",
            )
        ids.append(plugin_id)
    return ids


def _enable_dynamic_plugins(relay: ClaudeRelaySettings) -> None:
    """Enable each dynamic plugin the run names, in the Relay config this run owns.

    A `[[plugins.dynamic]]` record only references a plugin; Relay keeps whether it is enabled as lifecycle state
    beside the config file, and checks the trust policy when it is enabled. So a plugin the host wrote into the run's
    `plugins.toml` stays off until `nemo-relay plugins enable` runs against the same config. A plugin that cannot be
    enabled stops the start: its checks must never be silently absent."""

    for plugin_id in _dynamic_plugin_ids(relay.plugin_config):
        try:
            done = subprocess.run(
                [str(relay.gateway.executable), "--config", str(relay.gateway.config_path), "plugins", "enable", plugin_id],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise AdapterRelayError(
                "claude_relay_plugin_enable_failed", "NeMo Relay could not run to enable a dynamic plugin"
            ) from error
        if done.returncode != 0:
            raise AdapterRelayError(
                "claude_relay_plugin_enable_failed",
                f"NeMo Relay refused to enable the dynamic plugin '{plugin_id}'; see its trust policy",
                metadata={"plugin_id": plugin_id},
            )


def _start_relay_gateway(
    runtime_context: RuntimeContext,
    base_dir: str,
    relay: ClaudeRelaySettings | None,
) -> subprocess.Popen[Any] | None:
    if relay is None or relay.external_gateway:
        return None
    _enable_dynamic_plugins(relay)
    try:
        return relay_gateway.start_relay_gateway(
            launch=relay.gateway,
            cwd=resolve_cwd(runtime_context, base_dir),
        )
    except relay_gateway.RelayGatewayError as error:
        raise AdapterRelayError(
            "claude_relay_start_failed",
            "NeMo Relay gateway failed to start",
            metadata={"gateway_log_path": str(relay.gateway.log_path)},
        ) from error


def _cleanup_relay(
    relay: ClaudeRelaySettings | None,
    gateway_process: subprocess.Popen[Any] | None,
) -> AdapterRelayError | None:
    cleanup_error: AdapterRelayError | None = None
    if gateway_process is not None:
        try:
            relay_gateway.stop_relay_gateway(gateway_process)
        except relay_gateway.RelayGatewayError:
            cleanup_error = AdapterRelayError(
                "claude_relay_stop_failed",
                "NeMo Relay gateway failed to stop",
                metadata={
                    "gateway_log_path": str(relay.gateway.log_path)
                    if relay is not None
                    else ""
                },
            )
    if relay is not None and relay.plugin_path.exists() and not _preserve_tmp():
        try:
            shutil.rmtree(relay.plugin_path)
        except OSError:
            if cleanup_error is None:
                cleanup_error = AdapterRelayError(
                    "claude_relay_cleanup_failed",
                    "Claude Relay hook configuration could not be removed",
                )
    return cleanup_error


def _validate_result_session(
    current_session_id: str | None, result: ResultMessage
) -> dict[str, Any] | None:
    if current_session_id is not None and result.session_id != current_session_id:
        return _failure(
            "claude_session_mismatch",
            "Claude session identity changed during the runtime",
        )
    return None


def _as_lifecycle_error(error: ClaudeAdapterError) -> lifecycle.LifecycleError:
    return lifecycle.LifecycleError(
        error.code,
        error.message,
        metadata=error.metadata,
    )


def _sdk_lifecycle_error(error: BaseException) -> lifecycle.LifecycleError:
    output = sdk_failure(error)
    reported = output["error"]
    return lifecycle.LifecycleError(
        reported["code"],
        reported["message"],
        retryable=reported["retryable"],
        metadata=reported.get("metadata"),
    )


class ClaudeRuntime:
    """One connected Claude SDK client owned by a Fabric runtime."""

    def __init__(self) -> None:
        """Create an unstarted runtime with no Claude Code client."""
        self._agent_config: AgentConfig | None = None
        self._fabric_runtime_id: str | None = None
        self._claude_session_id: str | None = None
        self._client: ClaudeSDKClient | None = None
        self._cost_total: float | None = None
        self._relay: ClaudeRelaySettings | None = None
        self._gateway_process: subprocess.Popen[Any] | None = None
        self._mcp_config_path: Path | None = None
        # Names of MCP servers already warned about as unavailable.
        self._mcp_warned: set[str] = set()
        self._unusable = False
        self._health_lock = asyncio.Lock()
        self._health_task: asyncio.Task | None = None
        self._active_invoke_task: asyncio.Task | None = None
        self._delegation: PackageDelegation | None = None
        self._hook_bearer: str | None = None

    async def check(self, level: str) -> dict[str, Any]:
        """Observe the owned Claude CLI and its read-only MCP status interface."""
        unknown = health_transport.unobserved_health
        sources = {
            "live": "fabric.adapter.liveness",
            "active": "fabric.adapter.interface",
            "ready": "fabric.adapter.readiness",
        }
        if level not in sources:
            return {**unknown("unsupported_level"), "outcome": "unsupported"}
        client, config = self._client, self._agent_config
        transport = getattr(client, "_transport", None)
        # The pinned SDK owns this process object for the connected CLI.
        process = (
            transport._process
            if isinstance(transport, SubprocessCLITransport)
            else None
        )
        if client is None or config is None or process is None:
            return unknown("runtime_unavailable")

        def observed(outcome: str, reason: str | None) -> dict[str, Any]:
            if (
                self._client is not client
                or self._agent_config is not config
                or client._transport is not transport
                or transport._process is not process
            ):
                return unknown("observation_changed")
            if process.returncode is not None:
                outcome, reason = "failed", "agent_exited"
            elif level != "live" and (self._unusable or not transport.is_ready()):
                outcome, reason = "failed", "endpoint_unavailable"
            return {
                "outcome": outcome,
                "reason_code": reason,
                "activity": "stopped"
                if reason == "agent_exited"
                else "busy"
                if self._active_invoke_task is not None
                and not self._active_invoke_task.done()
                else "idle",
                "source": sources[level],
                "observed_at": datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }

        if process.returncode is not None or level == "live":
            return observed("passed", None)
        if self._unusable or not transport.is_ready():
            return observed("failed", "endpoint_unavailable")

        try:
            async with self._health_lock:
                await self._settle_mcp_status_request()
                snapshot = observed("passed", None)
                if snapshot["outcome"] != "passed":
                    return snapshot
                task = self._start_mcp_status_request(client)
                await asyncio.wait({task})
                response = task.result()
        except Exception:
            return observed("unknown", "probe_error")

        if not isinstance(response, dict) or not isinstance(
            response.get("mcpServers"), list
        ):
            return observed("unknown", "probe_error")
        names = set()
        for server in response["mcpServers"]:
            if (
                not isinstance(server, dict)
                or not isinstance(server.get("name"), str)
                or not server["name"]
                or server["name"] in names
                or not isinstance(server.get("status"), str)
                or server.get("status")
                not in {"connected", "pending", "failed", "needs-auth", "disabled"}
            ):
                return observed("unknown", "probe_error")
            names.add(server["name"])
        return observed("passed", None)

    async def _settle_mcp_status_request(self) -> None:
        """Wait for the previous native status request; call under the lock."""

        # SDK 0.2.166 does not remove cancelled control requests. Keep at most
        # one native request until its own bounded wait ends.
        if self._health_task is not None:
            await asyncio.wait({self._health_task})

    def _start_mcp_status_request(self, client: ClaudeSDKClient) -> asyncio.Task:
        """Start one native status request; call under the lock after settling."""

        task = asyncio.create_task(client.get_mcp_status())
        self._health_task = task

        def completed(task: asyncio.Task) -> None:
            """Forget the finished status request and retrieve its outcome."""
            if self._health_task is task:
                self._health_task = None
            if not task.cancelled():
                task.exception()

        task.add_done_callback(completed)
        return task

    async def _unavailable_mcp_servers(
        self,
        client: ClaudeSDKClient,
        config: AgentConfig,
        timeout: float,
    ) -> list[dict[str, str]] | None:
        """Read the current unavailable MCP servers from Claude Code itself.

        Claude Code keeps its own MCP connection state for the life of the CLI
        process, so each result reports the state after its turn. ``None``
        means the state could not be observed and the report is omitted.
        """

        if config.mcp is None or not config.mcp.servers:
            return []
        try:
            async with asyncio.timeout(timeout):
                async with self._health_lock:
                    await self._settle_mcp_status_request()
                    task = self._start_mcp_status_request(client)
                    await asyncio.wait({task})
            response = task.result()
        except Exception:
            LOGGER.warning("Claude MCP server status could not be observed")
            return None
        unavailable = unavailable_mcp_servers(config, response)
        if unavailable is None:
            LOGGER.warning("Claude returned a malformed MCP server status")
            return None
        mcp_availability.warn(
            "Claude",
            [entry for entry in unavailable if entry["name"] not in self._mcp_warned],
        )
        self._mcp_warned.update(entry["name"] for entry in unavailable)
        return unavailable

    async def start(self, payload: dict[str, Any]) -> None:
        """Start the Claude Code client for the configured agent."""
        if self._client is not None:
            raise lifecycle.LifecycleError(
                "claude_runtime_already_started",
                "Claude runtime is already started",
            )
        diagnostics = _StartupDiagnostics()
        try:
            agent_config = payload["config"]
            runtime_context = _runtime_context(payload)
            base_dir = common_utils.base_dir(payload)
            model = _selected_model_config(agent_config)
            fabric_runtime_id = runtime_context.runtime_id
            self._hook_bearer = _take_hook_bearer(agent_config, runtime_context)
            relay = prepare_claude_relay(
                common_utils.agent_name(payload),
                model,
                runtime_context,
                base_dir,
                settings=_settings(agent_config),
            )
            self._relay = relay
            self._gateway_process = _start_relay_gateway(
                runtime_context, base_dir, relay
            )
            options = build_options(
                agent_config, runtime_context, base_dir, relay=relay, hook_bearer=self._hook_bearer
            )
            if isinstance(options.mcp_servers, Path):
                self._mcp_config_path = options.mcp_servers

            options.stderr = diagnostics.capture
            delegation = PackageDelegation(_extension(agent_config, _AGENTS_KEY), _settings(agent_config))
            delegation.configure(options)
            client = ClaudeSDKClient(options)
            delegation.client = client
            await client.connect()
            self._delegation = delegation
        except ClaudeAdapterError as error:
            self._cleanup_failed_start()
            raise _as_lifecycle_error(error) from error
        except ClaudeSDKError as error:
            self._cleanup_failed_start()
            reported = _sdk_lifecycle_error(error)
            reported.metadata.update(diagnostics.metadata())
            raise reported from error
        except BaseException:
            self._cleanup_failed_start()
            raise
        finally:
            diagnostics.close()

        self._agent_config = agent_config
        self._fabric_runtime_id = fabric_runtime_id
        self._client = client
        self._mcp_warned = set()
        # A new Claude Code process starts its running cost total at zero.
        self._cost_total = 0.0

    async def invoke(
        self,
        request: AgentRunRequest,
        runtime_context: RuntimeContext,
    ) -> AgentRunResult:
        self._active_invoke_task = asyncio.current_task()
        try:
            return await self._invoke(request, runtime_context)
        finally:
            self._active_invoke_task = None

    async def _guardrails_model_refusal(self, agent_config: AgentConfig) -> str | None:
        """Why NeMo Guardrails refuses this invocation's model, or None when it may run."""
        check = guardrails_model_check(agent_config, self._hook_bearer)
        return None if check is None else await asyncio.to_thread(check)

    async def _invoke(
        self,
        request: AgentRunRequest,
        runtime_context: RuntimeContext,
    ) -> AgentRunResult:
        """Run one query and normalize its result, including MCP availability."""
        client = self._client
        agent_config = self._agent_config
        fabric_runtime_id = self._fabric_runtime_id
        if client is None or agent_config is None or fabric_runtime_id is None:
            raise lifecycle.LifecycleError(
                "claude_runtime_not_started",
                "Claude runtime is not started",
            )
        if runtime_context.runtime_id != fabric_runtime_id:
            raise lifecycle.LifecycleError(
                "claude_runtime_mismatch",
                "Claude invocation does not match the connected runtime",
            )
        if self._unusable:
            return _agent_run_result(
                _failure(
                    "claude_runtime_unavailable",
                    "Claude runtime cannot accept another invocation after a runtime failure",
                )
            )

        invocation_deadline = lifecycle.invocation_deadline(runtime_context)
        try:
            prompt = request_prompt(request)
        except ClaudeAdapterError as error:
            output = adapter_failure(error)
        except ClaudeSDKError as error:
            output = sdk_failure(error)
        else:
            refused = await self._guardrails_model_refusal(agent_config)
            if refused is not None:
                return _agent_run_result(_failure("claude_model_refused", refused))
            relay = self._relay
            atif_before = (
                relay_artifacts.snapshot_atif_files(relay.plugin_config)
                if relay is not None
                and relay_artifacts.expects_local_atif(relay.plugin_config)
                else None
            )
            output = await self._run_query(
                client,
                prompt,
                _remaining_timeout(invocation_deadline),
            )
            if (
                output.get("completed")
                and relay is not None
                and atif_before is not None
            ):
                atif_timeout = min(
                    relay_artifacts.ATIF_FINALIZATION_TIMEOUT_SECONDS,
                    _remaining_timeout(invocation_deadline),
                )
                finalized = await relay_artifacts.wait_for_finalized_atif(
                    relay.plugin_config, atif_before, timeout_seconds=atif_timeout
                )
                if finalized is None:
                    self._unusable = True
                    return _agent_run_result(
                        _relay_output(
                            adapter_failure(
                                AdapterRelayError(
                                    "claude_relay_atif_timeout",
                                    "NeMo Relay did not finalize an ATIF artifact before the deadline",
                                    metadata={"timeout_seconds": atif_timeout},
                                )
                            ),
                            relay,
                            artifacts=[],
                        )
                    )

        if not self._unusable:
            unavailable = await self._unavailable_mcp_servers(
                client,
                agent_config,
                min(
                    MCP_STATUS_TIMEOUT_SECONDS,
                    _remaining_timeout(invocation_deadline),
                ),
            )
            if mcp := mcp_availability.output_block(unavailable or []):
                output["mcp"] = mcp
        if self._relay is not None:
            output = _relay_output(output, self._relay)
        return _agent_run_result(output)

    async def _run_query(
        self,
        client: ClaudeSDKClient,
        prompt: str,
        remaining_timeout: float,
    ) -> dict[str, Any]:
        """Run one SDK query and normalize its terminal result."""

        messages: list[Message] = []
        result: ResultMessage | None = None
        deadline = asyncio.timeout(remaining_timeout)
        try:
            async with deadline:
                await client.query(prompt)
                async for message in client.receive_response():
                    if self._delegation and isinstance(message, TaskNotificationMessage):
                        self._delegation.finish(message.task_id)
                    if getattr(message, "subtype", None) == "init":
                        data = getattr(message, "data", {})
                        if isinstance(data, dict) and isinstance(data.get("claude_code_version"), str):
                            from nemo_fabric_adapters.common.provenance import record_version

                            record_version("claude", data["claude_code_version"], "harness:claude_init")
                    if isinstance(message, ResultMessage):
                        result = message
                    else:
                        messages.append(message)
        except (TimeoutError, ClaudeSDKError) as error:
            self._unusable = True
            await self._interrupt_failed_invocation()
            output = (
                _failure("timeout", "Claude invocation timed out")
                if deadline.expired()
                else sdk_failure(error)
            )
        except Exception:
            # Claude Agent SDK 0.2.120 can yield an error ResultMessage and then
            # raise a plain Exception while closing the response stream.
            self._unusable = True
            if result is None or not _result_failed(result):
                raise
            LOGGER.exception("Claude SDK stream raised after a failed terminal result")
            output = self._normalize_invocation(messages, result)
        else:
            if result is None:
                self._unusable = True
                output = _failure(
                    "claude_missing_result", "Claude returned no terminal result"
                )
            else:
                output = self._normalize_invocation(messages, result)
        if self._delegation is not None and self._delegation.failure:
            self._unusable = True
            return _failure("timeout", self._delegation.failure)
        return output

    def _normalize_invocation(
        self,
        messages: list[Message],
        result: ResultMessage,
    ) -> dict[str, Any]:
        try:
            output = normalize_result(messages, result)
            output["cost_usd"] = self._invocation_cost(messages, result)
            if not output["failed"]:
                invalid_session = _validate_result_session(
                    self._claude_session_id, result
                )
                if invalid_session is not None:
                    self._unusable = True
                    return invalid_session
                self._claude_session_id = result.session_id
            return output
        except ClaudeAdapterError as error:
            self._unusable = True
            return adapter_failure(error)

    def _invocation_cost(
        self,
        messages: list[Message],
        result: ResultMessage,
    ) -> float | None:
        """Convert Claude Code's running cost total into this invocation's cost.

        Every invocation of the runtime runs on one Claude Code process, whose
        ``total_cost_usd`` accumulates across invocations. The lifecycle host
        runs invocations one at a time, so the difference between successive
        totals is this invocation's cost. A missing, non-finite, or negative
        total leaves this invocation and the next one unknown, because the next
        total has no baseline. A decreasing total or a conversation reset leaves
        this invocation unknown and makes its total the new baseline.
        """

        previous = self._cost_total
        total = result.total_cost_usd
        if (
            not isinstance(total, (int, float))
            or isinstance(total, bool)
            or not math.isfinite(total)
            or total < 0
        ):
            total = None
        self._cost_total = total
        reset = any(
            isinstance(message, ConversationResetMessage) for message in messages
        )
        if total is None or previous is None or reset or total < previous:
            return None
        # Drop float subtraction noise such as 0.19999999999999998. A tenth of a
        # nanodollar is far below the price of a single token.
        return round(total - previous, 10)

    async def stop(self) -> None:
        client = self._client
        self._client = None
        self._hook_bearer = None
        if self._delegation is not None:
            await self._delegation.close()
            self._delegation = None
        self._agent_config = None
        self._fabric_runtime_id = None
        self._claude_session_id = None
        self._unusable = True

        disconnect_error: BaseException | None = None
        try:
            if client is not None:
                await client.disconnect()
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                LOGGER.exception("Claude SDK client failed to disconnect")
            disconnect_error = error
        finally:
            cleanup_error = _cleanup_relay(self._relay, self._gateway_process)
            self._relay = None
            self._gateway_process = None
            _cleanup_mcp_config(self._mcp_config_path)
            self._mcp_config_path = None
        if isinstance(disconnect_error, asyncio.CancelledError):
            raise disconnect_error
        if disconnect_error is not None:
            if cleanup_error is not None:
                LOGGER.error(
                    "Claude Relay cleanup also failed during disconnect: %s",
                    cleanup_error.code,
                )
            raise lifecycle.LifecycleError(
                "claude_disconnect_failed",
                "Claude SDK client failed to disconnect",
            ) from disconnect_error
        if cleanup_error is not None:
            raise _as_lifecycle_error(cleanup_error)

    def _cleanup_failed_start(self) -> None:
        self._hook_bearer = None
        cleanup_error = _cleanup_relay(self._relay, self._gateway_process)
        self._relay = None
        self._gateway_process = None
        _cleanup_mcp_config(self._mcp_config_path)
        self._mcp_config_path = None
        if cleanup_error is not None:
            LOGGER.error(
                "Claude runtime cleanup after start failure also failed: %s",
                cleanup_error.code,
            )

    async def _interrupt_failed_invocation(self) -> None:
        if self._client is None:
            return
        try:
            async with asyncio.timeout(5):
                await self._client.interrupt()
        except Exception:
            LOGGER.exception("Claude SDK invocation could not be interrupted")


def main() -> None:
    """Serve the persistent local-host lifecycle protocol."""

    lifecycle.serve(ClaudeRuntime, config_loader=AgentConfig.from_mapping)



# Selected software reported by the shared lifecycle host; no dependency scan.
PROVENANCE_HARNESS = "claude"
PROVENANCE_PACKAGES = (
    ("adapter", "nemo-fabric-adapters-claude", "nemo_fabric_adapters.claude.adapter"),
    ("harness", "claude-agent-sdk", "claude_agent_sdk"),
)

if __name__ == "__main__":
    main()
