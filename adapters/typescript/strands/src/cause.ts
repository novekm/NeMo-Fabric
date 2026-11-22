// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * A safe cause for a failed model request.
 *
 * The Strands CLI's error text can carry credentials, URLs and prompt content, so the adapter never forwards it. This
 * module reads that text only to find a fixed set of known tokens, and builds the cause from those tokens and from the
 * adapter's own configuration (the provider and the model id). No substring of the error text is copied: a value that is
 * not in the lists below cannot appear in the result.
 */

export type CauseClass = "model_call_failed" | "model_call_unreachable";

export interface CauseDetail {
  class: CauseClass;
  provider?: string;
  model?: string;
  http_status?: number;
  provider_error_code?: string;
  network_error?: string;
  reason?: string;
}

/** Error codes a model provider returns, by their published names. Anything else is not reported. */
export const PROVIDER_ERROR_CODES = [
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
] as const;

/** Transport failures, each with the text that identifies it. */
const NETWORK_ERRORS: ReadonlyArray<readonly [string, RegExp]> = [
  ["TLS_NO_ALPN", /no application protocol/iu],
  ["ECONNREFUSED", /\bECONNREFUSED\b/u],
  ["ENOTFOUND", /\bENOTFOUND\b/u],
  ["ETIMEDOUT", /\bETIMEDOUT\b/u],
  ["ECONNRESET", /\bECONNRESET\b/u],
  ["EACCES", /\bEACCES\b/u],
];

/**
 * The reasons a model request fails, each found by a fixed phrase. The phrases are the ones the Strands CLI prints for
 * the failures observed on a lab host (the CLI maps the provider's error to a plain sentence and prints neither the
 * provider's error name nor an HTTP status); `access_denied` and `throttled` use the provider's standard wording and
 * have not been observed there. The phrase is matched, never copied.
 */
export const REASONS: ReadonlyArray<readonly [string, RegExp]> = [
  ["model_identifier_invalid", /provided model identifier is invalid/iu],
  ["model_end_of_life", /reached the end of its life/iu],
  ["on_demand_throughput_unsupported", /on-demand throughput/iu],
  ["max_tokens_exceeds_limit", /maximum tokens you requested exceeds/iu],
  ["tool_use_streaming_unsupported", /(?:doesn['\u2019]t|does not) support tool use/iu],
  ["invalid_api_key", /invalid api key/iu],
  ["access_denied", /(?:don['\u2019]t|do not) have access to the model|not authorized to perform|access denied/iu],
  ["throttled", /too many requests|rate exceeded|throttl/iu],
];

const PROVIDER = /^[a-z][a-z0-9_-]{0,31}$/u;
const MODEL = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/u;

/** The provider and the model id from the adapter's own model name (`bedrock/<id>`, `litellm/<id>`). */
export function modelOf(name: string | undefined): { provider?: string; model?: string } {
  if (name === undefined) return {};
  const slash = name.indexOf("/");
  const provider = slash < 0 ? undefined : name.slice(0, slash);
  const model = slash < 0 ? name : name.slice(slash + 1);
  return {
    ...(provider !== undefined && PROVIDER.test(provider) ? { provider } : {}),
    ...(MODEL.test(model) ? { model } : {}),
  };
}

/**
 * The cause of a failed model request, or undefined when the text names nothing known.
 * `errorText` is read and dropped; it is never part of the result.
 */
export function classifyModelFailure(errorText: string, modelName: string | undefined): CauseDetail | undefined {
  const text = errorText.slice(0, 20_000);
  const code = PROVIDER_ERROR_CODES.find((known) => new RegExp(`\\b${known}\\b`, "u").test(text));
  const statusMatch = /(?:\bstatus(?:\s*code)?\s*[:=]?\s*|\bHTTP\s*\/?\s*[\d.]*\s*|\bhttpStatusCode\s*[:=]?\s*)([1-5]\d\d)\b/iu.exec(text);
  const status = statusMatch === null ? undefined : Number(statusMatch[1]);
  const network = NETWORK_ERRORS.find(([, pattern]) => pattern.test(text))?.[0];
  const reason = REASONS.find(([, pattern]) => pattern.test(text))?.[0];
  if (code === undefined && status === undefined && network === undefined && reason === undefined) return undefined;
  const { provider, model } = modelOf(modelName);
  const failedClass: CauseClass = network !== undefined && code === undefined && status === undefined ? "model_call_unreachable" : "model_call_failed";
  return {
    class: failedClass,
    ...(provider === undefined ? {} : { provider }),
    ...(model === undefined ? {} : { model }),
    ...(status === undefined ? {} : { http_status: status }),
    ...(code === undefined ? {} : { provider_error_code: code }),
    ...(network === undefined ? {} : { network_error: network }),
    ...(reason === undefined ? {} : { reason }),
  };
}

/** Whether a value has exactly the shape this module produces. The runtime layers check the same rules. */
export function isCauseDetail(value: unknown): value is CauseDetail {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const allowed = ["class", "provider", "model", "http_status", "provider_error_code", "network_error", "reason"];
  if (Object.keys(record).some((key) => !allowed.includes(key))) return false;
  if (record.class !== "model_call_failed" && record.class !== "model_call_unreachable") return false;
  if (record.provider !== undefined && !(typeof record.provider === "string" && PROVIDER.test(record.provider))) return false;
  if (record.model !== undefined && !(typeof record.model === "string" && MODEL.test(record.model))) return false;
  if (record.http_status !== undefined && !(Number.isInteger(record.http_status) && (record.http_status as number) >= 100 && (record.http_status as number) <= 599)) return false;
  if (record.provider_error_code !== undefined && !PROVIDER_ERROR_CODES.includes(record.provider_error_code as never)) return false;
  if (record.network_error !== undefined && !NETWORK_ERRORS.some(([name]) => name === record.network_error)) return false;
  if (record.reason !== undefined && !REASONS.some(([name]) => name === record.reason)) return false;
  return true;
}
