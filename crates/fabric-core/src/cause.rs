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
const FIELDS: [&str; 6] = [
    "class",
    "provider",
    "model",
    "http_status",
    "provider_error_code",
    "network_error",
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
}
