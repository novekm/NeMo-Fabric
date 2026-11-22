// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";

import { classifyModelFailure, isCauseDetail, modelOf } from "../dist/cause.js";

const TOKEN = "bedrock-api-key-FAKETOKEN0123456789abcdefABCDEF";

test("a refused model request is reported by provider, model, status and the provider's code", () => {
  const cause = classifyModelFailure(
    `AccessDeniedException: User is not authorized (status code: 403) Authorization: Bearer ${TOKEN} https://bedrock-runtime.us-east-1.amazonaws.com/model/x/converse-stream?X-Amz-Signature=${TOKEN}`,
    "bedrock/nvidia.nemotron-super-3-120b",
  );
  assert.deepEqual(cause, {
    class: "model_call_failed",
    provider: "bedrock",
    model: "nvidia.nemotron-super-3-120b",
    http_status: 403,
    provider_error_code: "AccessDeniedException",
  });
  assert.equal(isCauseDetail(cause), true);
});

test("the token and the rest of the error text are in no field", () => {
  const texts = [
    `ValidationException: ${TOKEN} is not a valid key; request https://example.test/path?token=${TOKEN} failed with HTTP 400`,
    `${TOKEN} status 429 ThrottlingException Bearer ${TOKEN} api_key=${TOKEN} password=hunter2`,
    `connect ECONNREFUSED 10.0.0.1:443 with header authorization: Bearer ${TOKEN}`,
    `unknown failure Bearer ${TOKEN} AKIAIOSFODNN7EXAMPLE sk-live-123`,
  ];
  for (const text of texts) {
    const cause = classifyModelFailure(text, "bedrock/some.model-v1:0");
    const encoded = JSON.stringify(cause ?? {});
    assert.equal(encoded.includes(TOKEN), false, text);
    assert.equal(encoded.includes("hunter2"), false);
    assert.equal(encoded.includes("AKIA"), false);
    assert.equal(encoded.includes("sk-live"), false);
    assert.equal(encoded.includes("://"), false, "no URL");
    if (cause !== undefined) assert.equal(isCauseDetail(cause), true);
  }
  assert.equal(classifyModelFailure(texts[3], "bedrock/m"), undefined, "nothing known, nothing reported");
});

test("a transport failure is its own class, and a missing HTTP/2 negotiation is named", () => {
  assert.deepEqual(
    classifyModelFailure("The pending stream has been canceled (caused by: tlsv1 alert no application protocol)", "bedrock/m"),
    { class: "model_call_unreachable", provider: "bedrock", model: "m", network_error: "TLS_NO_ALPN" },
  );
  assert.equal(classifyModelFailure("connect ECONNREFUSED 1.2.3.4:443", "litellm/x").network_error, "ECONNREFUSED");
});

test("an unknown provider code is not reported, and a made-up object is not a cause", () => {
  assert.equal(classifyModelFailure("SecretLeakException status 500", "bedrock/m").provider_error_code, undefined);
  assert.equal(isCauseDetail({ class: "model_call_failed", provider_error_code: TOKEN }), false);
  assert.equal(isCauseDetail({ class: "model_call_failed", message: "text" }), false);
  assert.equal(isCauseDetail({ class: "other" }), false);
  assert.equal(isCauseDetail({ class: "model_call_failed", http_status: 99 }), false);
  assert.deepEqual(modelOf("bedrock/a b"), { provider: "bedrock" }, "a model id with a space is dropped");
});
