# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep package delegation within Claude Code's named, foreground subagents."""

import asyncio
import logging

from claude_agent_sdk import ClaudeSDKClient, HookMatcher

# These Claude tools can spawn or resume an agent outside the named foreground call.
OTHER_DELEGATION_TOOLS = ("SendMessage", "TeamCreate", "Workflow")
SPAWN_TOOLS = ("Agent", "Task")
LOGGER = logging.getLogger(__name__)


def deny(reason):
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


class PackageDelegation:
    def __init__(self, agents, settings):
        self.agents = agents
        self.depth = settings.get("max_subagent_depth")
        self.parallel = settings.get("max_concurrent_subagents")
        self.client: ClaudeSDKClient | None = None
        self.active: set[str] = set()
        self.timers: dict[str, asyncio.TimerHandle] = {}
        self.pending_stops: set[asyncio.Task] = set()
        self.failure: str | None = None

    @property
    def enabled(self):
        return (
            self.depth is not None
            or self.parallel is not None
            or any(
                set(agent) & {"max_depth", "max_parallel", "timeout_seconds"}
                for agent in self.agents.values()
            )
        )

    def configure(self, options):
        if not self.enabled:
            return
        # Keep the parent's SDK stream open until its child returns. Background
        # results and resumes can escape a foreground invocation's lifetime.
        options.env.update(
            {
                "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
                "CLAUDE_CODE_FORK_SUBAGENT": "0",
            }
        )
        if self.depth is not None:
            options.env["CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH"] = str(
                max(1, self.depth)
            )
        if self.parallel is not None:
            options.env["CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"] = str(self.parallel)
        hooks = options.hooks or {}
        for event, callback in (
            ("PreToolUse", self.check_spawn),
            ("SubagentStart", self.started),
            ("SubagentStop", self.stopped),
        ):
            hooks.setdefault(event, []).append(HookMatcher(hooks=[callback]))
        options.hooks = hooks

    async def check_spawn(self, data, _tool_id, _context):
        tool = data.get("tool_name")
        if tool in OTHER_DELEGATION_TOOLS:
            return deny("The package delegates through named foreground agents only")
        if tool not in SPAWN_TOOLS:
            return {}
        parent = data.get("agent_type")
        if self.depth == 0 or (
            data.get("agent_id")
            and (
                self.depth == 1
                or parent not in self.agents
                or self.agents[parent].get("max_depth") == 0
            )
        ):
            return deny("The agent's delegation depth is exhausted")
        request = data.get("tool_input", {})
        if (
            request.get("subagent_type") not in self.agents
            or request.get("run_in_background")
            or any(request.get(key) for key in ("resume", "team_name", "name"))
        ):
            return deny("The package can only start a named agent in the foreground")
        if self.parallel is not None and len(self.active) >= self.parallel:
            return deny("Concurrent subagent limit reached for this package")
        return {}

    async def started(self, data, _tool_id, _context):
        agent_id, name = data["agent_id"], data["agent_type"]
        # A rejected PreToolUse has no matching PostToolUse. Only a child that
        # actually starts owns a slot, including when a policy refuses a sibling.
        if self.parallel is not None and len(self.active) >= self.parallel:
            await self.stop_child(agent_id)
            return {}
        self.active.add(agent_id)
        limit = self.agents.get(name, {}).get("timeout_seconds")
        if limit is not None:
            loop = asyncio.get_running_loop()
            self.timers[agent_id] = loop.call_later(limit, self.expire, agent_id)
        return {}

    async def stopped(self, data, _tool_id, _context):
        self.finish(data["agent_id"])
        return {}

    def finish(self, agent_id: str) -> None:
        self.active.discard(agent_id)
        timer = self.timers.pop(agent_id, None)
        if timer is not None:
            timer.cancel()

    def expire(self, agent_id):
        self.timers.pop(agent_id, None)
        task = asyncio.create_task(self.stop_child(agent_id))
        self.pending_stops.add(task)
        task.add_done_callback(self.pending_stops.discard)

    async def stop_child(self, agent_id):
        try:
            async with asyncio.timeout(3):
                await self.client.stop_task(agent_id)
                self.active.discard(agent_id)
        except Exception:
            # A failed cancellation cannot leave the child using its model or tools.
            self.failure = "Claude Code failed to stop the bounded subagent"
            # The pinned SDK's subprocess transport owns this CLI. Revoke the
            # whole runtime immediately if its per-task control channel failed.
            transport = getattr(self.client, "_transport", None)
            process = getattr(transport, "_process", None)
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            try:
                await self.client.disconnect()
            except Exception:
                LOGGER.warning(
                    "The failed Claude runtime could not complete transport cleanup"
                )

    async def close(self):
        for timer in self.timers.values():
            timer.cancel()
        self.timers.clear()
        self.active.clear()
        if self.pending_stops:
            await asyncio.gather(*self.pending_stops, return_exceptions=True)
