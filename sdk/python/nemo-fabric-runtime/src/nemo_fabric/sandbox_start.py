# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start an agent package inside an OpenShell sandbox made for that run.

``Fabric.start_agent_package(..., environment=...)`` uses these helpers. They
read the sandbox policy the package carries, check what the host can check
before a sandbox is created, and name what is missing. Nothing here talks to
OpenShell; the sandbox itself is made by the OpenShell environment provider.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .errors import FabricConfigError

PROVIDER_BINARY = "fabric-environment-openshell"
PROVIDER_ENV = "NEMO_FABRIC_OPEN_SHELL_PROVIDER"
# What a package folder holds for OpenShell, below the policy part's folder.
POLICY_FILE = Path("openshell") / "policy.yaml"
CODE = "sandbox_requirements_unmet"


def _unmet(problems: list[str], *, details: Mapping[str, Any] | None = None):
    listed = "; ".join(problems)
    return FabricConfigError(
        f"The sandbox cannot be created, so nothing was started. Missing: {listed}",
        stage="agent_package",
        code=CODE,
        details={"missing": list(problems), **dict(details or {})},
    )


def environment_mapping(environment: Any) -> dict[str, Any]:
    """The environment block as a plain mapping, from a model or a mapping."""

    if hasattr(environment, "model_dump"):
        data = environment.model_dump(mode="json", exclude_none=True)
    elif isinstance(environment, Mapping):
        data = dict(environment)
    else:
        raise FabricConfigError(
            "The environment of an agent package start must be an EnvironmentConfig or a mapping",
            stage="agent_package",
            code="package_options_invalid",
            details={"subject": "environment"},
        )
    if data.get("provider") != "openshell":
        raise FabricConfigError(
            "Only the openshell environment provider starts a package in a sandbox",
            stage="agent_package",
            code="package_options_invalid",
            details={"subject": "environment.provider"},
        )
    return data


def package_policy_files(report: Any) -> list[tuple[str, Path]]:
    """The OpenShell policy files of the policy parts the package declares.

    A policy part keeps its OpenShell rendering at ``openshell/policy.yaml``
    in the part's folder. A part with no such file is not in the result.
    """

    found: list[tuple[str, Path]] = []
    for check in report.digests:
        address = check.address or ""
        if not address.startswith("$/policies/") or not check.path:
            continue
        candidate = Path(check.path) / POLICY_FILE
        if candidate.is_file():
            found.append((address, candidate))
    return found


def resolve_policy(report: Any, settings: Mapping[str, Any]) -> tuple[str | None, str]:
    """The sandbox policy text and where it came from.

    In order: ``settings.policy_yaml`` as given, ``settings.policy_file`` (a
    path on this host), then the OpenShell file of the package's own policy
    part. Two policy parts with OpenShell files are refused: a sandbox takes
    one policy and Fabric does not merge them. No source gives ``None`` and
    the sandbox gets OpenShell's default policy.
    """

    if settings.get("policy_yaml"):
        return str(settings["policy_yaml"]), "environment.settings.policy_yaml"
    if settings.get("policy_file"):
        path = Path(str(settings["policy_file"]))
        try:
            return path.read_text(encoding="utf-8"), f"policy_file {path}"
        except OSError as error:
            raise _unmet([f"the policy file {path} cannot be read ({error.strerror})"]) from error
    files = package_policy_files(report)
    if len(files) > 1:
        raise _unmet(
            [
                "one policy: the package has OpenShell files for "
                + ", ".join(address for address, _ in files)
                + "; a sandbox takes one, so name one in environment.settings.policy_file"
            ]
        )
    if files:
        address, path = files[0]
        return path.read_text(encoding="utf-8"), f"package policy {address}"
    return None, "none (OpenShell's default policy)"


def provider_binary() -> str | None:
    explicit = os.environ.get(PROVIDER_ENV)
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else None
    return shutil.which(PROVIDER_BINARY)


def preflight(environment: Mapping[str, Any], *, tcp_timeout: float = 3.0) -> list[str]:
    """What the host can check before it asks for a sandbox. Empty when all is in place."""

    problems: list[str] = []
    if provider_binary() is None:
        problems.append(
            f"the OpenShell provider program: {PROVIDER_ENV} names no executable file and "
            f"{PROVIDER_BINARY} is not on PATH"
        )
    settings = environment.get("settings") or {}
    image = str(settings.get("image") or "")
    if not image:
        problems.append("environment.settings.image: the sandbox image, by digest or local image id")
    elif not (image.startswith("sha256:") or "@sha256:" in image):
        problems.append(
            f"environment.settings.image {image!r}: must be pinned by an OCI '@sha256:' digest "
            "or a local Docker 'sha256:' image id"
        )
    gateway = (environment.get("connection") or {}).get("gateway")
    if not gateway:
        problems.append("environment.connection.gateway: the OpenShell gateway address")
    else:
        parsed = urlparse(str(gateway) if "://" in str(gateway) else f"//{gateway}")
        if not parsed.hostname or not parsed.port:
            problems.append(f"environment.connection.gateway {gateway!r}: needs a host and a port")
        else:
            try:
                socket.create_connection((parsed.hostname, parsed.port), tcp_timeout).close()
            except OSError as error:
                problems.append(
                    f"the OpenShell gateway at {parsed.hostname}:{parsed.port} does not answer "
                    f"({error.strerror or type(error).__name__})"
                )
    for name in literal_credentials(environment):
        problems.append(
            f"{name}: a credential is never given to a sandbox as a value; register it in an OpenShell "
            "provider on the gateway and name that provider in environment.settings.providers"
        )
    for name in environment.get("env_names") or []:
        if name not in os.environ:
            problems.append(f"environment variable {name} (named in environment.env_names) is not set here")
    return problems


_CREDENTIAL_NAME = re.compile(
    r"(SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_?KEY|CREDENTIAL|BEARER|PRIVATE_?KEY)", re.IGNORECASE
)
_PLACEHOLDER = "openshell:resolve:"


def literal_credentials(environment: Mapping[str, Any]) -> list[str]:
    """Names in ``environment.env`` or ``env_names`` that look like credentials.

    A sandbox never receives a credential as a value. It gets one through an
    OpenShell provider (``settings.providers``): the sandbox holds a
    placeholder, and the gateway's egress proxy puts the value into the
    request. A placeholder value is accepted.
    """

    named = list((environment.get("env") or {}).items())
    named += [(name, os.environ.get(name, "")) for name in environment.get("env_names") or []]
    return sorted(
        {
            name
            for name, value in named
            if _CREDENTIAL_NAME.search(name) and not str(value).startswith(_PLACEHOLDER)
        }
    )


def start_failure_hint(environment: Mapping[str, Any]) -> str:
    """What to look at when the in-sandbox start fails with no readable reason."""

    env = environment.get("env") or {}
    notes = [
        "The sandbox does not inherit the image's ENV or this host's environment.",
        "Everything the in-sandbox Fabric server and the harness need must be in "
        "environment.env, or named in environment.env_names, at create time.",
    ]
    if "ADAPTER_PYTHON" not in env:
        notes.append(
            "A python adapter needs ADAPTER_PYTHON (the image's interpreter) in environment.env."
        )
    return " ".join(notes)


def rewrite_package_paths(value: Any, host_dir: str, sandbox_dir: str) -> Any:
    """Replace the package folder's host path with its path in the sandbox, in every string.

    The package is loaded and checked on the host, so the mapped config names
    host paths (a skill folder, for one). The sandbox holds the same folder at
    another path, named by ``environment.settings.package_path``.
    """

    host_dir = host_dir.rstrip("/")
    sandbox_dir = sandbox_dir.rstrip("/")
    if isinstance(value, str):
        if value == host_dir or value.startswith(host_dir + "/"):
            return sandbox_dir + value[len(host_dir):]
        return value
    if isinstance(value, list):
        return [rewrite_package_paths(item, host_dir, sandbox_dir) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_package_paths(item, host_dir, sandbox_dir) for key, item in value.items()}
    return value


def with_guardrails_url(config: Any, url: str, sandbox_name: str | None = None) -> Any:
    """The mapped config with the harness's ``nemo_guardrails`` url set to ``url``.

    The harness asks that server about each tool call. Inside a sandbox the
    host's loopback address is not reachable, so the caller names an address
    the sandbox can reach, in ``environment.settings.guardrails_url``.
    """

    harness = config.harness
    if harness is None:
        raise _unmet(["a harness in the config: environment.settings.guardrails_url sets its tool-call check"])
    current = harness.settings.get("nemo_guardrails")
    setting = {**(current if isinstance(current, Mapping) else {}), "url": url}
    if sandbox_name:
        setting["sandbox_name"] = sandbox_name
    settings = {**harness.settings, "nemo_guardrails": setting}
    return config.model_copy(update={"harness": harness.model_copy(update={"settings": settings})})


def policy_names_endpoint(policy: str | None, url: str) -> bool:
    """Whether the policy text names the host and port of ``url`` as a network endpoint."""

    if not policy:
        return False
    parsed = urlparse(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return bool(parsed.hostname) and bool(
        re.search(rf"host:\s*[\"']?{re.escape(parsed.hostname)}[\"']?\s*\n\s*port:\s*{port}\b", policy)
    )


def policy_sha256(policy: str | None) -> str | None:
    """sha256 of the policy bytes handed to OpenShell (utf-8 text), or None when no policy is given."""

    if policy is None:
        return None
    import hashlib

    return "sha256:" + hashlib.sha256(policy.encode("utf-8")).hexdigest()
