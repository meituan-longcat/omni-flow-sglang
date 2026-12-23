//! Portable output values only. The original MM/Registry owns every receipt;
//! these descriptors do not authorize publication, retirement or resource IO.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Optional self-describing key declaring which array fields in a resource
/// metadata object accumulate across frames rather than replacing snapshots.
pub const INCREMENTAL_KEYS_FIELD: &str = "$incremental_keys";

/// Legacy default incremental array keys retained for backward compatibility
/// with producers that omit `$incremental_keys`.
const LEGACY_INCREMENTAL_RESOURCE_KEYS: [&str; 2] =
    ["native_complete_proofs", "native_output_rows"];

fn resolve_incremental_keys(resource: &Map<String, Value>) -> Result<Vec<String>, String> {
    if let Some(declared) = resource.get(INCREMENTAL_KEYS_FIELD) {
        let Some(items) = declared.as_array() else {
            return Err(format!("{INCREMENTAL_KEYS_FIELD} must be an array of strings"));
        };
        let mut keys = Vec::with_capacity(items.len());
        for item in items {
            let Some(name) = item.as_str() else {
                return Err(format!("{INCREMENTAL_KEYS_FIELD} entries must be strings"));
            };
            if name == INCREMENTAL_KEYS_FIELD {
                return Err(format!("{INCREMENTAL_KEYS_FIELD} cannot list itself"));
            }
            keys.push(name.to_owned());
        }
        return Ok(keys);
    }
    Ok(LEGACY_INCREMENTAL_RESOURCE_KEYS
        .iter()
        .map(|key| (*key).to_owned())
        .collect())
}
pub(crate) const META_FIELDS: &[&str] = &[
    "id",
    "prompt_tokens",
    "completion_tokens",
    "finish_reason",
    "output_token_logprobs",
    "input_token_logprobs",
    "output_top_logprobs",
    "input_top_logprobs",
    "output_token_ids_logprobs",
    "input_token_ids_logprobs",
    "hidden_states",
    "e2e_latency",
    "cached_tokens",
    "reasoning_tokens",
    "output_token_logprobs_length",
    "weight_version",
    "weight_versions",
    "image_tokens",
    "audio_tokens",
    "video_tokens",
    "cached_tokens_details",
    "dp_rank",
    "customized_info",
];

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomizedMetadata {
    pub tokens: Map<String, Value>,
    pub request: Map<String, Value>,
}

#[derive(Clone, Debug, Default)]
pub struct OutputMetadata {
    pub resource: Option<Map<String, Value>>,
    pub customized: Option<CustomizedMetadata>,
}
impl OutputMetadata {
    pub fn validate(&self) -> Result<(), String> {
        Self::validate_parts(self.resource.as_ref(), self.customized.as_ref())
    }
    pub fn validate_parts(
        resource: Option<&Map<String, Value>>,
        customized: Option<&CustomizedMetadata>,
    ) -> Result<(), String> {
        if let Some(resource) = resource {
            let incremental_keys = resolve_incremental_keys(resource)?;
            for key in &incremental_keys {
                if resource.get(key.as_str()).is_some_and(|value| !value.is_array()) {
                    return Err(format!(
                        "incremental resource metadata {key} must be an array"
                    ));
                }
            }
        }
        if let Some(customized) = customized {
            for (key, value) in &customized.tokens {
                if !value.is_array() || customized.request.contains_key(key) {
                    return Err(
                        "customized token columns must be arrays with distinct request keys".into(),
                    );
                }
            }
            if customized
                .tokens
                .keys()
                .chain(customized.request.keys())
                .any(|key| META_FIELDS.contains(&key.as_str()))
            {
                return Err("customized metadata collides with generation meta_info".into());
            }
        }
        Ok(())
    }
    /// Preserve token-column accumulation and replace the complete request
    /// snapshot, matching the original tokenizer consumer. Preflight is whole
    /// metadata before any mutation; cross-frame scope conflicts also reject.
    pub fn append(&mut self, delta: &Self) -> Result<(), String> {
        delta.validate()?;
        if let (Some(old), Some(new)) = (&self.customized, &delta.customized) {
            if old.tokens.keys().any(|key| new.request.contains_key(key))
                || new.tokens.keys().any(|key| old.request.contains_key(key))
            {
                return Err("customized metadata changed token/request scope".into());
            }
        }
        if let Some(delta) = &delta.resource {
            let delta_declared = delta.contains_key(INCREMENTAL_KEYS_FIELD);
            let existing_declared = self
                .resource
                .as_ref()
                .is_some_and(|existing| existing.contains_key(INCREMENTAL_KEYS_FIELD));
            let mut keep_keys = if let Some(existing) = self.resource.as_ref() {
                resolve_incremental_keys(existing)?
            } else {
                Vec::new()
            };
            let delta_keys = if delta_declared || !existing_declared {
                resolve_incremental_keys(delta)?
            } else {
                Vec::new()
            };
            for key in &delta_keys {
                if !keep_keys.iter().any(|existing| existing == key) {
                    keep_keys.push(key.clone());
                }
            }
            for key in &keep_keys {
                if delta.get(key.as_str()).is_some_and(|value| !value.is_array()) {
                    return Err(format!(
                        "incremental resource metadata {key} must be an array"
                    ));
                }
            }
            if let Some(existing) = self.resource.as_ref() {
                for key in &delta_keys {
                    if existing
                        .get(key.as_str())
                        .is_some_and(|value| !value.is_array())
                    {
                        return Err(format!(
                            "incremental resource metadata {key} changed snapshot/incremental scope"
                        ));
                    }
                }
            }
            let resource = self.resource.get_or_insert_with(Map::new);
            // A present resource map is the complete current snapshot of its
            // nonincremental fields. Declared incremental arrays accumulate across
            // frames; None means no resource update; Some(empty) clears the
            // snapshot while preserving accepted earlier incremental records.
            resource.retain(|key, _| {
                key == INCREMENTAL_KEYS_FIELD
                    || keep_keys.iter().any(|candidate| candidate == key)
            });
            for (key, value) in delta {
                if key == INCREMENTAL_KEYS_FIELD {
                    continue;
                }
                if keep_keys.iter().any(|candidate| candidate == key) {
                    resource
                        .entry(key.clone())
                        .or_insert_with(|| Value::Array(Vec::new()))
                        .as_array_mut()
                        .expect("validated resource metadata")
                        .extend(
                            value
                                .as_array()
                                .expect("validated resource metadata")
                                .iter()
                                .cloned(),
                        );
                } else {
                    resource.insert(key.clone(), value.clone());
                }
            }
            if delta_declared || existing_declared {
                resource.insert(
                    INCREMENTAL_KEYS_FIELD.to_owned(),
                    Value::Array(keep_keys.into_iter().map(Value::String).collect()),
                );
            }
        }
        if let Some(delta) = &delta.customized {
            let customized = self
                .customized
                .get_or_insert_with(CustomizedMetadata::default);
            for (key, value) in &delta.tokens {
                customized
                    .tokens
                    .entry(key.clone())
                    .or_insert_with(|| Value::Array(Vec::new()))
                    .as_array_mut()
                    .expect("validated token column")
                    .extend(
                        value
                            .as_array()
                            .expect("validated token column")
                            .iter()
                            .cloned(),
                    );
            }
            customized.request = delta.request.clone();
        }
        Ok(())
    }
    pub fn customized_json(&self) -> Option<String> {
        self.customized.as_ref().map(|customized| {
            use serde::ser::{SerializeMap, Serializer};
            let mut out = Vec::new();
            let mut serializer = serde_json::Serializer::new(&mut out);
            let mut map = serializer
                .serialize_map(Some(customized.tokens.len() + customized.request.len()))
                .expect("serialize_map into Vec");
            for (key, value) in &customized.tokens {
                map.serialize_entry(key, value).expect("serialize token entry");
            }
            for (key, value) in &customized.request {
                map.serialize_entry(key, value).expect("serialize request entry");
            }
            map.end().expect("end customized_json map");
            String::from_utf8(out).expect("serde_json emits valid UTF-8")
        })
    }
    pub fn resource_json(&self) -> Option<String> {
        self.resource
            .as_ref()
            .map(|values| serde_json::to_string(values).expect("serialize resource_json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn self_describing_incremental_keys_accumulate_arbitrary_arrays() {
        let mut acc = OutputMetadata::default();
        let d1 = OutputMetadata {
            resource: Some(
                json!({
                    "$incremental_keys": ["custom_events"],
                    "custom_events": [{"seq": 1}],
                    "cursor": 10
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
            customized: None,
        };
        let d2 = OutputMetadata {
            resource: Some(
                json!({
                    "$incremental_keys": ["custom_events"],
                    "custom_events": [{"seq": 2}],
                    "cursor": 20
                })
                .as_object()
                .unwrap()
                .clone(),
            ),
            customized: None,
        };
        acc.append(&d1).unwrap();
        acc.append(&d2).unwrap();
        let res = acc.resource.as_ref().unwrap();
        assert_eq!(res["custom_events"], json!([{"seq": 1}, {"seq": 2}]));
        assert_eq!(res["cursor"], json!(20));
        // Follow-up frame omitting `$incremental_keys` still accumulates declared keys
        // and rejects non-array writes without mutating existing state.
        let d3 = OutputMetadata {
            resource: Some(
                json!({"custom_events": [{"seq": 3}], "cursor": 30})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            customized: None,
        };
        acc.append(&d3).unwrap();
        let res = acc.resource.as_ref().unwrap();
        assert_eq!(
            res["custom_events"],
            json!([{"seq": 1}, {"seq": 2}, {"seq": 3}])
        );
        assert_eq!(res["$incremental_keys"], json!(["custom_events"]));
        assert_eq!(res["cursor"], json!(30));

        let bad = OutputMetadata {
            resource: Some(json!({"custom_events": "not-an-array"}).as_object().unwrap().clone()),
            customized: None,
        };
        assert!(acc.append(&bad).is_err());
        assert_eq!(acc.resource.as_ref().unwrap()["cursor"], json!(30));
    }
}
