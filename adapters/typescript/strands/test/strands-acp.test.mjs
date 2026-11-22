// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import {
  chmod,
  mkdir,
  mkdtemp,
  readFile,
  rm,
  writeFile,
  access,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { StrandsAdapterRuntime } from "../dist/runtime.js";
import {
  normalizeUsage,
  StrandsAcpSessionFactory,
} from "../dist/strands-acp.js";

async function fixture(t) {
  const bin = await mkdtemp(join(tmpdir(), "fabric-strands-test-"));
  t.after(() => rm(bin, { recursive: true, force: true }));
  const source = fileURLToPath(
    new URL("./fixtures/acp-agent.mjs", import.meta.url),
  );
  const script = `import(${JSON.stringify(new URL("./fixtures/acp-agent.mjs", import.meta.url).href)});\n`;
  if (process.platform === "win32") {
    const root = join(bin, "node_modules/@strands-agents/cli/bin");
    await mkdir(root, { recursive: true });
    await writeFile(join(root, "strands.js"), script);
  } else {
    await writeFile(
      join(bin, "strands"),
      '#!/bin/sh\nexec "$TEST_NODE_EXECUTABLE" "$TEST_STRANDS_FIXTURE" "$@"\n',
    );
    await chmod(join(bin, "strands"), 0o755);
  }
  return {
    agentName: "test",
    baseDir: bin,
    config: {
      models: {
        default: {
          provider: "openai",
          model: "local",
          base_url: "http://localhost:8000/v1",
        },
      },
      harness: { settings: { builtin_tools: [] } },
    },
    runtimeContext: {
      runtime_id: "runtime",
      invocation_id: "start",
      request_id: "request",
      artifacts: {},
      environment: {
        environment_id: "environment",
        provider: "local",
        ownership: "caller_owned",
        control_location: "external_control",
        workspace: bin,
        env: {
          PATH: `${bin}${delimiter}${process.env.PATH ?? ""}`,
          TEST_NODE_EXECUTABLE: process.execPath,
          TEST_STRANDS_FIXTURE: source,
          TEST_STRANDS_STATE: join(bin, "state.json"),
        },
      },
    },
  };
}

async function started(t, input) {
  const session = await new StrandsAcpSessionFactory().create(input);
  t.after(() => session.stop());
  return JSON.parse(
    await readFile(input.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"),
  );
}

test("loads one generated agent project and no longer passes the agent as flags", async (t) => {
  const none = await fixture(t);
  const first = await new StrandsAcpSessionFactory().create(none);
  t.after(() => first.stop());
  const noneState = JSON.parse(
    await readFile(none.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"),
  );
  assert.deepEqual(noneState.args.slice(0, 2), ["--acp-server", "--agent"]);
  assert.ok(noneState.args[2].endsWith(join("project", "agent", "agent.ts")));
  assert.equal(noneState.args.includes("--skills"), false);
  assert.deepEqual(noneState.spec.lead.skills, []);

  const input = await fixture(t);
  const skill = join(input.baseDir, "skills", "review");
  await mkdir(skill, { recursive: true });
  await writeFile(join(skill, "SKILL.md"), "---\nname: review\ndescription: Review\n---\nReview.\n");
  input.config.skills = { paths: ["skills/review"] };
  const second = await new StrandsAcpSessionFactory().create(input);
  t.after(() => second.stop());
  const state = JSON.parse(
    await readFile(input.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"),
  );
  assert.equal(state.spec.lead.skills.length, 1);
  assert.ok(state.spec.lead.skills[0].endsWith(join("skills", "review")));
});

test("refuses a skill path that holds no SKILL.md", async (t) => {
  const input = await fixture(t);
  await mkdir(join(input.baseDir, "empty"), { recursive: true });
  input.config.skills = { paths: ["empty"] };
  await assert.rejects(
    new StrandsAcpSessionFactory().create(input),
    (error) => error.code === "strands_skill_invalid",
  );
});

test("preserves real ACP session history, isolates runtime state, and uses per-invocation usage", async (t) => {
  const input = await fixture(t);
  input.config.instructions = {
    system: { mode: "append", content: "--instruction-text" },
  };
  const previousSecret = process.env.TEST_UNRELATED_SECRET;
  process.env.TEST_UNRELATED_SECRET = "must-not-leak";
  t.after(() => {
    if (previousSecret === undefined) delete process.env.TEST_UNRELATED_SECRET;
    else process.env.TEST_UNRELATED_SECRET = previousSecret;
  });
  const factory = new StrandsAcpSessionFactory();
  const first = await factory.create(input);
  t.after(() => first.stop());
  const state = JSON.parse(
    await readFile(
      input.runtimeContext.environment.env.TEST_STRANDS_STATE,
      "utf8",
    ),
  );
  assert.notEqual(state.home, process.env.HOME);
  assert.equal(state.endpoint, "http://localhost:8000/v1");
  assert.equal(state.hasKey, true);
  assert.equal(state.unrelatedSecret, undefined);
  assert.equal(state.spec.lead.model, "litellm/local");
  assert.equal(state.spec.lead.instructions, "--instruction-text");
  assert.ok(state.agentSource.includes("backgroundTasks: false"));
  const scheduled = [];
  const originalSetTimeout = globalThis.setTimeout;
  const timer = t.mock.method(globalThis, "setTimeout", (callback, milliseconds, ...args) => {
    scheduled.push(milliseconds);
    return originalSetTimeout(callback, milliseconds, ...args);
  });
  const one = await first.prompt("secret-token");
  timer.mock.restore();
  assert.ok(!scheduled.includes(300_000), "an omitted deadline must not schedule the former five-minute cap");
  const two = await first.prompt("recall");
  assert.equal(two.text, "secret-token");
  assert.equal(one.usage.input_tokens, 11);
  assert.equal(two.usage.input_tokens, 12);
  assert.equal(
    two.usage.extensions["nemo_fabric.detailed_token_usage.v1"]
      .cache_write_input_tokens,
    1,
  );
  const second = await factory.create(input);
  t.after(() => second.stop());
  assert.notEqual(second.id, first.id);
  assert.equal((await second.prompt("recall")).text, "EMPTY");
  await first.stop();
  await first.stop();
  await assert.rejects(access(state.home), { code: "ENOENT" });
});

test("passes MCP servers into the first ACP session and cleans up on timeout", async (t) => {
  const input = await fixture(t);
  input.config.mcp = {
    servers: {
      probe: { transport: "stdio", url: process.execPath, args: ["probe.mjs"] },
    },
  };
  const session = await new StrandsAcpSessionFactory().create(input);
  t.after(() => session.stop());
  const result = await session.prompt("mcp");
  assert.equal(JSON.parse(result.text)[0].name, "probe");
  await assert.rejects(session.prompt("hang", 25), {
    code: "timeout",
    metadata: {
      owner: "adapter",
      timeout_seconds: 0.025,
      cause_code: "strands_prompt_timeout",
      native_code: "acp_prompt_timeout",
    },
  });
  await session.stop();
});

test("keeps missing and invalid usage unknown without rejecting the completed result", () => {
  for (const usage of [
    undefined,
    { inputTokens: 1, outputTokens: 1, totalTokens: 3 },
    { inputTokens: 1.5, outputTokens: 2, totalTokens: 3.5 },
    { inputTokens: 1, outputTokens: 2, totalTokens: 3, cachedReadTokens: 5 },
  ])
    assert.equal(normalizeUsage(usage), undefined);
  assert.equal(
    normalizeUsage({ inputTokens: 2, outputTokens: 1, totalTokens: 3 })
      .cached_input_tokens,
    undefined,
  );
});

test("fails before launch when an explicitly named model credential is missing", async (t) => {
  const input = await fixture(t);
  input.config.models.default.api_key_env = "FABRIC_TEST_STRANDS_MISSING_KEY";
  await assert.rejects(new StrandsAcpSessionFactory().create(input), {
    code: "strands_credential_missing",
  });
});

test("removes temporary CLI state after partial startup and keeps diagnostics private", async (t) => {
  const input = await fixture(t);
  input.runtimeContext.environment.env.TEST_STRANDS_FAIL_START = "1";
  await assert.rejects(
    new StrandsAcpSessionFactory().create(input),
    (error) =>
      error.code === "strands_start_failed" &&
      !error.message.includes("PRIVATE_STARTUP_DETAIL"),
  );
  const state = JSON.parse(
    await readFile(
      input.runtimeContext.environment.env.TEST_STRANDS_STATE,
      "utf8",
    ),
  );
  await assert.rejects(access(state.home), { code: "ENOENT" });
});

test("omits ambiguous zero cache counts while preserving positive counts and token totals", () => {
  for (const [read, write] of [[0, 0], [2, 0], [0, 3], [2, 3]]) {
    const usage = normalizeUsage({
      inputTokens: 10, outputTokens: 5, totalTokens: 15,
      cachedReadTokens: read, cachedWriteTokens: write,
    });
    const detail = usage.extensions["nemo_fabric.detailed_token_usage.v1"];
    assert.equal(usage.input_tokens, 10);
    assert.equal(usage.output_tokens, 5);
    assert.equal(usage.total_tokens, 15);
    assert.equal(usage.input_tokens_include_cache, true);
    assert.equal(detail.output_tokens_include_reasoning, true);
    assert.equal(Object.hasOwn(detail, "reasoning_tokens"), false);
    assert.equal(Object.hasOwn(usage, "cached_input_tokens"), read > 0);
    assert.equal(Object.hasOwn(detail, "cached_input_tokens"), read > 0);
    assert.equal(Object.hasOwn(detail, "cache_write_input_tokens"), write > 0);
    if (read > 0) {
      assert.equal(usage.cached_input_tokens, read);
      assert.equal(detail.cached_input_tokens, read);
    }
    if (write > 0) assert.equal(detail.cache_write_input_tokens, write);
  }
});

test("retains a timed-out runtime session until process cleanup succeeds", { skip: process.platform === "win32" }, async (t) => {
  const input = await fixture(t);
  const descendantState = join(input.baseDir, "descendant.json");
  input.runtimeContext.environment.env.TEST_STRANDS_DESCENDANT_STATE = descendantState;
  const runtime = new StrandsAdapterRuntime(new StrandsAcpSessionFactory());
  await runtime.start(input);
  const { pid: parent } = JSON.parse(await readFile(input.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"));
  const { pid: child } = JSON.parse(await readFile(descendantState, "utf8"));
  const originalKill = process.kill.bind(process);
  // Deny the first stop's group signal and its fallback to the agent itself.
  let deniedTerminations = 2;
  const kill = t.mock.method(process, "kill", (pid, signal) => {
    if (Math.abs(pid) === parent && signal === "SIGTERM" && deniedTerminations > 0) {
      deniedTerminations -= 1;
      throw Object.assign(new Error("termination denied"), { code: "EPERM" });
    }
    return originalKill(pid, signal);
  });
  t.after(async () => {
    const cleanup = [
      () => kill.mock.restore(),
      ...[parent, child].map((pid) => () => {
        try { originalKill(pid, "SIGKILL"); } catch (error) {
          if (error.code !== "ESRCH") throw error;
        }
      }),
      () => runtime.stop(),
    ];
    const results = await Promise.allSettled(cleanup.map(async (step) => step()));
    const failures = results.filter((result) => result.status === "rejected");
    if (failures.length > 0) {
      throw new AggregateError(failures.map((result) => result.reason), "Test process cleanup failed");
    }
  });
  await assert.rejects(
    runtime.invoke({ input: "hang" }, { ...input.runtimeContext, deadline_millis: Date.now() + 50 }),
    (error) =>
      error.code === "timeout" &&
      error.metadata?.owner === "adapter" &&
      error.metadata?.cause_code === "strands_prompt_timeout" &&
      error.metadata?.native_code === "acp_prompt_timeout",
  );
  originalKill(child, 0);
  await assert.rejects(runtime.invoke({ input: "next" }, input.runtimeContext), { code: "strands_not_started" });
  await assert.rejects(runtime.start(input), { code: "strands_already_started" });
  await runtime.stop();
  for (const pid of [parent, child]) {
    let running = true;
    for (let attempt = 0; attempt < 200; attempt++) {
      try {
        originalKill(pid, 0);
        if (process.platform === "linux") {
          const status = await readFile(`/proc/${pid}/stat`, "utf8");
          if (status.slice(status.lastIndexOf(")") + 2).startsWith("Z")) { running = false; break; }
        }
      } catch (error) {
        if (error.code !== "ESRCH" && error.code !== "ENOENT") throw error;
        running = false;
        break;
      }
      await delay(10);
    }
    assert.equal(running, false, `Process ${pid} survived runtime.stop()`);
  }
  const attempts = kill.mock.callCount();
  await runtime.stop();
  assert.equal(kill.mock.callCount(), attempts);
});

test("health uses the owned ACP child while the prompt remains blocked", { timeout: 10_000 }, async (t) => {
  const input = await fixture(t);
  const runtime = new StrandsAdapterRuntime(new StrandsAcpSessionFactory());
  await runtime.start(input);
  t.after(() => runtime.stop());
  assert.equal((await runtime.check("live")).outcome, "passed");
  assert.equal((await runtime.check("active")).outcome, "unsupported");
  assert.equal((await runtime.check("ready")).outcome, "unsupported");
  const invocation = runtime.invoke({ input: "hang" }, input.runtimeContext);
  const rejection = assert.rejects(invocation);
  await delay(20);
  const result = await runtime.check("live");
  assert.equal(result.outcome, "passed");
  assert.equal(result.activity, "busy");
  const { pid } = JSON.parse(await readFile(input.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"));
  process.kill(pid, "SIGTERM");
  await rejection;
  await runtime.stop();
  const stopped = await runtime.check("live");
  assert.equal(stopped.outcome, "unknown");
  assert.equal(stopped.reason_code, "runtime_unavailable");
});

test("health reports an owned ACP child exit before another invocation", { timeout: 10_000 }, async (t) => {
  const input = await fixture(t);
  const runtime = new StrandsAdapterRuntime(new StrandsAcpSessionFactory());
  await runtime.start(input);
  t.after(() => runtime.stop());
  const { pid } = JSON.parse(await readFile(input.runtimeContext.environment.env.TEST_STRANDS_STATE, "utf8"));
  assert.equal((await runtime.check("live")).outcome, "passed");
  process.kill(pid, "SIGKILL");
  const deadline = Date.now() + 2000;
  let result;
  do {
    result = await runtime.check("live");
    if (result.outcome === "failed") break;
    assert.ok(Date.now() < deadline, "native process exit was not observed");
    await delay(5);
  } while (true);
  assert.equal(result.reason_code, "agent_exited");
  assert.equal(result.activity, "stopped");
  assert.ok(Number.isFinite(Date.parse(result.observed_at)));
});

test("the HTTP/1.1 shim swaps the HTTP/2 handler of every load of @smithy/node-http-handler", async (t) => {
  const { BEDROCK_HTTP1_SHIM } = await import("../dist/strands-acp.js");
  const { mkdtemp, mkdir, writeFile } = await import("node:fs/promises");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { execFileSync } = await import("node:child_process");
  const dir = await mkdtemp(join(tmpdir(), "http1-shim-"));
  await mkdir(join(dir, "node_modules/@smithy/node-http-handler"), { recursive: true });
  await writeFile(
    join(dir, "node_modules/@smithy/node-http-handler/index.js"),
    "class NodeHttpHandler { static create() { return 'h1' } }\nclass NodeHttp2Handler { static create() { return 'h2' } }\nmodule.exports = { NodeHttpHandler, NodeHttp2Handler, other: 1 }\n",
  );
  await writeFile(join(dir, "shim.cjs"), BEDROCK_HTTP1_SHIM);
  await writeFile(join(dir, "use.cjs"), "const m = require('@smithy/node-http-handler'); console.log(m.NodeHttp2Handler.create(), m.NodeHttpHandler.create(), m.other)\n");
  assert.equal(execFileSync(process.execPath, ["--require", join(dir, "shim.cjs"), join(dir, "use.cjs")], { cwd: dir }).toString().trim(), "h1 h1 1");
  assert.equal(execFileSync(process.execPath, [join(dir, "use.cjs")], { cwd: dir }).toString().trim(), "h2 h1 1");
});


test("a refused model request fails with a safe cause and no secret anywhere in the error", async (t) => {
  const input = await fixture(t);
  input.config.models = { default: { provider: "bedrock", model: "nvidia.nemotron-super-3-120b" } };
  const session = await new StrandsAcpSessionFactory().create(input);
  t.after(() => session.stop());
  let caught;
  try {
    await session.prompt("deny");
  } catch (error) {
    caught = error;
  }
  assert.ok(caught, "the prompt must fail");
  assert.equal(caught.code, "strands_session_failed");
  assert.deepEqual(caught.metadata?.cause_detail, {
    class: "model_call_failed",
    provider: "bedrock",
    model: "nvidia.nemotron-super-3-120b",
    http_status: 403,
    provider_error_code: "AccessDeniedException",
  });
  const everything = JSON.stringify({ message: caught.message, code: caught.code, metadata: caught.metadata, stack: String(caught.stack).split("\n")[0] });
  assert.equal(everything.includes("FAKETOKEN"), false);
  assert.equal(everything.includes("amazonaws"), false);
});
