// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A safe cause for a failed model request.
//!
//! An adapter that cannot show the target's error text, because it may carry a credential, a URL or prompt content,
//! can still say what kind of failure it was. The cause is a small object with a fixed set of classes and fields, each
//! value checked against a fixed list or a strict shape. Every layer that carries it (the adapter, the runtime server,
//! the environment provider, this crate) checks the same rules and drops what does not pass, so a token cannot travel
//! in a field.

use serde_json::{Map, Value};

/// The classes of failure a cause can name.
pub const CAUSE_CLASSES: [&str; 2] = ["model_call_failed", "model_call_unreachable"];
/// Error codes a model provider returns, by their published names.
pub const PROVIDER_ERROR_CODES: [&str; 15] = [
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
];
/// Transport failures.
pub const NETWORK_ERRORS: [&str; 6] = [
    "TLS_NO_ALPN",
    "ECONNREFUSED",
    "ENOTFOUND",
    "ETIMEDOUT",
    "ECONNRESET",
    "EACCES",
];
/// Reasons a model request fails, each found by a fixed phrase by the adapter.
pub const REASONS: [&str; 8] = [
    "access_denied",
    "invalid_api_key",
    "max_tokens_exceeds_limit",
    "model_end_of_life",
    "model_identifier_invalid",
    "on_demand_throughput_unsupported",
    "throttled",
    "tool_use_streaming_unsupported",
];
const FIELDS: [&str; 7] = [
    "class",
    "provider",
    "model",
    "http_status",
    "provider_error_code",
    "network_error",
    "reason",
];

fn provider_ok(value: &str) -> bool {
    let mut chars = value.chars();
    value.len() <= 32
        && chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

fn model_ok(value: &str) -> bool {
    let mut chars = value.chars();
    value.len() <= 128
        && chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-'))
}

/// The cause when `value` has exactly the allowed shape, and nothing otherwise.
pub fn safe_cause_detail(value: &Value) -> Option<Map<String, Value>> {
    let object = value.as_object()?;
    if object.keys().any(|key| !FIELDS.contains(&key.as_str())) {
        return None;
    }
    if !CAUSE_CLASSES.contains(&object.get("class")?.as_str()?) {
        return None;
    }
    for (key, field) in object {
        let ok = match key.as_str() {
            "class" => true,
            "provider" => field.as_str().is_some_and(provider_ok),
            "model" => field.as_str().is_some_and(model_ok),
            "http_status" => field.as_u64().is_some_and(|n| (100..=599).contains(&n)),
            "provider_error_code" => field
                .as_str()
                .is_some_and(|c| PROVIDER_ERROR_CODES.contains(&c)),
            "network_error" => field.as_str().is_some_and(|c| NETWORK_ERRORS.contains(&c)),
            "reason" => field.as_str().is_some_and(|c| REASONS.contains(&c)),
            _ => false,
        };
        if !ok {
            return None;
        }
    }
    Some(object.clone())
}

/// One line for a message: `model_call_failed provider=bedrock model=x http_status=403 provider_error_code=AccessDeniedException`.
pub fn describe_cause(detail: &Map<String, Value>) -> String {
    let mut text = detail
        .get("class")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    for key in &FIELDS[1..] {
        if let Some(value) = detail.get(*key) {
            let rendered = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            text.push_str(&format!(" {key}={rendered}"));
        }
    }
    text
}

/// The adapter metadata keys a failed lifecycle operation may carry, and the one shape each may have.
/// Any other key, and any value of another shape (a longer string, an object, a path), is dropped: an adapter's
/// error metadata can hold text from a provider or a CLI, and this is what keeps that text from reaching a caller.
const METADATA_IDENTIFIER_KEYS: [&str; 10] = [
    "owner",
    "cause_code",
    "native_code",
    "effects",
    "transport",
    "mode",
    "field",
    "server",
    "skill",
    "stage",
];
const METADATA_NUMBER_KEYS: [&str; 2] = ["timeout_seconds", "deadline_millis"];
const METADATA_LIST_KEYS: [&str; 4] = ["tools", "supported_modes", "missing", "disabled"];
const METADATA_BOOL_KEYS: [&str; 1] = ["quarantine"];

fn identifier_ok(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && !text.starts_with("bedrock-api-key")
}

/// The adapter's error metadata reduced to what is safe to show: allowed keys with allowed shapes, and a valid
/// `cause_detail`. Everything else is removed.
pub fn safe_adapter_metadata(
    metadata: &std::collections::BTreeMap<String, Value>,
) -> std::collections::BTreeMap<String, Value> {
    let mut kept = std::collections::BTreeMap::new();
    for (key, value) in metadata {
        let key = key.as_str();
        let ok = if key == "cause_detail" {
            if let Some(valid) = safe_cause_detail(value) {
                kept.insert(key.to_string(), Value::Object(valid));
            }
            continue;
        } else if METADATA_IDENTIFIER_KEYS.contains(&key) {
            value.as_str().is_some_and(identifier_ok)
        } else if METADATA_NUMBER_KEYS.contains(&key) {
            value.as_f64().is_some_and(|n| n.is_finite() && n >= 0.0)
        } else if METADATA_BOOL_KEYS.contains(&key) {
            value.is_boolean()
        } else if METADATA_LIST_KEYS.contains(&key) {
            value
                .as_array()
                .is_some_and(|items| items.len() <= 32 && items.iter().all(|i| i.as_str().is_some_and(identifier_ok)))
        } else {
            false
        };
        if ok {
            kept.insert(key.to_string(), value.clone());
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TOKEN: &str = "bedrock-api-key-FAKETOKEN0123456789abcdefABCDEF";

    #[test]
    fn a_cause_of_the_allowed_shape_passes_and_is_described() {
        let cause = json!({"class": "model_call_failed", "provider": "bedrock",
            "model": "nvidia.nemotron-super-3-120b", "http_status": 403,
            "provider_error_code": "AccessDeniedException"});
        let detail = safe_cause_detail(&cause).expect("valid");
        assert_eq!(
            describe_cause(&detail),
            "model_call_failed provider=bedrock model=nvidia.nemotron-super-3-120b http_status=403 provider_error_code=AccessDeniedException"
        );
    }

    #[test]
    fn a_token_cannot_pass_in_any_field() {
        for (key, value) in [
            ("provider", json!(TOKEN)),
            ("model", json!(format!("{TOKEN}?X-Amz-Signature=1"))),
            ("model", json!("a b")),
            ("provider_error_code", json!(TOKEN)),
            ("provider_error_code", json!("AKIAIOSFODNN7EXAMPLE")),
            ("network_error", json!(TOKEN)),
            ("http_status", json!(TOKEN)),
            ("http_status", json!(99)),
            ("class", json!(TOKEN)),
        ] {
            let mut cause = json!({"class": "model_call_failed"});
            cause[key] = value;
            assert!(safe_cause_detail(&cause).is_none(), "{key}");
        }
        assert!(
            safe_cause_detail(&json!({"class": "model_call_failed", "message": TOKEN})).is_none()
        );
        assert!(
            safe_cause_detail(&json!({"class": "model_call_failed", "provider": "https://x"}))
                .is_none()
        );
        assert!(safe_cause_detail(&json!(TOKEN)).is_none());
    }

    #[test]
    fn adapter_metadata_keeps_only_allowed_shapes() {
        use std::collections::BTreeMap;
        let metadata: BTreeMap<String, Value> = BTreeMap::from([
            ("owner".to_string(), json!("adapter")),
            ("timeout_seconds".to_string(), json!(30)),
            ("tools".to_string(), json!(["shell", "read"])),
            ("effects".to_string(), json!(TOKEN)),
            ("server".to_string(), json!(format!("{TOKEN}?sig=1"))),
            ("missing".to_string(), json!(["ok", TOKEN])),
            ("path".to_string(), json!("/home/x/secret")),
            ("raw".to_string(), json!({"error": TOKEN})),
            ("cause_detail".to_string(), json!({"class": "model_call_failed", "reason": "invalid_api_key"})),
        ]);
        let kept = safe_adapter_metadata(&metadata);
        let text = serde_json::to_string(&kept).unwrap();
        assert!(!text.contains("FAKETOKEN") && !text.contains("secret"), "{text}");
        assert_eq!(kept.get("owner"), Some(&json!("adapter")));
        assert_eq!(kept.get("tools"), Some(&json!(["shell", "read"])));
        assert_eq!(kept.get("timeout_seconds"), Some(&json!(30)));
        assert!(kept.contains_key("cause_detail"));
        assert_eq!(kept.len(), 4);
    }
}
