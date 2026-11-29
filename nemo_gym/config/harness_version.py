# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate harness version settings in native and wrapped agent configurations."""

import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Collection, Mapping
from importlib import metadata
from pathlib import Path

from omegaconf import DictConfig


HERMES_REPOSITORY = "https://github.com/NousResearch/hermes-agent"
# These packages have portable bundle recipes or run from an existing wrapper image.
_WRAPPED_PACKAGES = {
    "claude_code_agent": ("claude_code_version", "@anthropic-ai/claude-code", "claude"),
    "cline_agent": ("cline_version", "cline", "cline"),
    "codex_agent": ("codex_version", "@openai/codex", "codex"),
    "kilocode_agent": ("kilo_version", "@kilocode/cli", "kilo"),
    "nemo_fabric_agent": ("nemo_fabric_version", "nemo-fabric", None),
    "terminus_2_agent": ("harbor_version", "harbor", None),
    "simple_strands_agent": ("simple_strands_version", "simple-strands-agent", None),
}


def harness_version_target(agent: str, config: DictConfig) -> tuple[str, DictConfig]:
    """Identify which agent consumes the version selector, including inside task wrappers."""
    if agent == "pi_sandboxed_agent":
        return "pi_agent", config
    kwargs = config.get("agent_kwargs")
    if isinstance(kwargs, DictConfig):
        if agent in {"harness_agent", "harness_exa_search"} and (name := config.get("agent")):
            # Both wrappers route these adapter IDs through NeMo Fabric.
            return ("nemo_fabric_agent" if name in {"deepagents", "mini_swe"} else f"{name}_agent"), kwargs
        if agent in {"anyswe_agent", "anyterminal_agent"}:
            module = (config.get("agent_server_module") or "").split(".")
            if len(module) == 3 and module[0] == "responses_api_agents" and module[2] == "app":
                return module[1], kwargs
    return agent, config


def wrapped_version_field(module: str, settings: Mapping[str, object]) -> str | None:
    """Identify a pin whose executable or package must be selected inside a wrapper's sandbox."""
    agent = module.removeprefix("responses_api_agents.").removesuffix(".app")
    package = _WRAPPED_PACKAGES.get(agent)
    return package[0] if package and isinstance(settings.get(package[0]), str) else None


def activate_wrapped_version(
    module: str, settings: Mapping[str, str], config_fields: Collection[str], *, runtime_dir: str | None = None
) -> None:
    """Use a selected CLI or verify the Python distribution that the sandboxed adapter will import."""
    agent = module.removeprefix("responses_api_agents.").removesuffix(".app")
    field, package, command = _WRAPPED_PACKAGES[agent]
    if field not in config_fields:
        raise ValueError(f"The Gym adapter installed in this sandbox does not support {field}")
    version = settings[field]
    if command:
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", version):
            return  # Leave existing npm specs to the adapter.
        if runtime_dir:
            root = Path(runtime_dir)
            manifest = root / "lib/node_modules" / package / "package.json"
            binary = root / "bin" / command
            if manifest.is_file() and binary.is_file() and json.loads(manifest.read_text()).get("version") == version:
                # Expose only the selected CLI ahead of the task image's tools, preserving its python and pip.
                active = shutil.which(command)
                if not active or Path(active).resolve() != binary.resolve():
                    bindir = Path(tempfile.mkdtemp(prefix="gym-agent-bin-"))
                    (bindir / command).symlink_to(binary)
                    os.environ["PATH"] = str(bindir) + os.pathsep + os.environ.get("PATH", "")
                return
        os.environ["NEMO_GYM_SELECTED_NPM_CLI"] = command
        return
    dist = metadata.distribution(package)
    if agent == "simple_strands_agent":
        source = json.loads(dist.read_text("direct_url.json") or "{}")
        installed = source.get("vcs_info", {}).get("commit_id")
    else:
        installed = dist.version
    if installed != version:
        raise ValueError(f"Expected {package} {version} in the wrapper runtime, found {installed!r}")


def hermes_repository(settings: Mapping[str, object]) -> str:
    """Return the HTTPS GitHub repository whose Hermes release is selected."""
    repo = settings.get("hermes_repo") or HERMES_REPOSITORY
    if not isinstance(repo, str) or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo):
        raise ValueError("hermes_repo must be an HTTPS GitHub repository URL")
    return repo.removesuffix(".git")


def hermes_source_spec(settings: Mapping[str, object]) -> str | None:
    """Return the source selected by the supervisor for the Hermes worker or its portable installer."""
    revision = settings.get("hermes_version")
    if revision is None:
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Resolve hermes_version to a commit before starting the worker")
    return f"git+{hermes_repository(settings)}.git@{revision}"


def agent_bundle_pin(agent: str, settings: Mapping[str, object]) -> tuple[str, dict[str, str]]:
    """Return a cache directory suffix and installer environment for a versioned portable bundle."""
    name = agent.removesuffix("_agent")
    field = "harbor_version" if name == "terminus_2" else f"{name}_version"
    version = settings.get(field)
    if not isinstance(version, str) or not version:
        return "", {}
    if name == "hermes":
        source = hermes_source_spec(settings)
        assert source is not None
        version = source
        env = {"HERMES_SPEC": source}
    elif name == "openclaw":
        env = {"OPENCLAW_SPEC": f"openclaw@{version}"}
    elif name == "claude_code":
        env = {"CLAUDE_SPEC": f"@anthropic-ai/claude-code@{version}"}
    elif name == "nemo_fabric":
        env = {"NEMO_FABRIC_SPEC": f"nemo-fabric[mini-swe-agent,relay]=={version}"}
    elif name == "terminus_2":
        env = {"HARBOR_SPEC": f"harbor=={version}"}
    elif name in {"cline", "pi", "opencode"}:
        env = {f"{name.upper()}_VERSION": version}
    else:
        return "", {}
    # Legacy Pi settings also accept npm specs, which may contain path separators.
    return "_" + hashlib.sha256(version.encode()).hexdigest()[:16], env


def agent_launch_settings(
    module: str, settings: Mapping[str, object], *, runtime_dir: str, runtime_source: str
) -> tuple[dict[str, object], dict[str, str]]:
    """Return agent kwargs and the environment to set before the task process imports the agent."""
    kwargs = dict(settings)
    env: dict[str, str] = {}
    version = kwargs.get("opencode_version")
    if module == "responses_api_agents.hermes_agent.app" and (source := hermes_source_spec(settings)):
        env["HERMES_SPEC"] = source
    elif (
        module == "responses_api_agents.opencode_agent.app"
        and runtime_source == "auto"
        and isinstance(version, str)
        and version.startswith("2.")
        and kwargs.get("command", "opencode") == "opencode"
    ):
        # The auto installer verified this binary. Supplied bundles use the adapter's version-checked installer.
        kwargs["command"] = shlex.quote(f"{runtime_dir}/bin/opencode")
    return kwargs, env
