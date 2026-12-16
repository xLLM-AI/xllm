/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

//! Borrow C++ request fields for the duration of one render. The only JSON
//! text in the structured input is OpenAI's string-valued function arguments.

use super::invalid;
use minijinja::value::ValueKind;
use minijinja::{Error, Value};
use std::slice;

#[repr(C)]
struct RustChatString {
    data: *const u8,
    len: usize,
}

impl RustChatString {
    fn as_str(&self) -> Result<&str, Error> {
        if self.len == 0 {
            return Ok("");
        }
        // The request and model own these bytes until rust_chat_render_to returns.
        let bytes = unsafe { slice::from_raw_parts(self.data, self.len) };
        simdutf8::compat::from_utf8(bytes).map_err(invalid)
    }
}

// C layout: a uint32_t tag followed by an aligned union, as in renderer.h.
#[repr(C, u32)]
#[allow(dead_code)] // C++ constructs the variants.
enum RustChatValue {
    Null,
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    String(RustChatString),
    Arguments(RustChatString),
    Array(usize),
    Object(usize),
    HistoryArguments(RustChatString),
}

extern "C" {
    fn rust_chat_warn_invalid_arguments(len: usize);
}

#[repr(C)]
pub struct RustChatField {
    key: RustChatString,
    value: RustChatValue,
}

// A container's span covers all its descendants, so siblings can be visited
// without searching for delimiters or allocating an intermediate JSON tree.
fn entries(
    mut fields: &[RustChatField],
) -> impl Iterator<Item = (&RustChatField, &[RustChatField])> {
    std::iter::from_fn(move || {
        let (field, rest) = fields.split_first()?;
        let len = match field.value {
            RustChatValue::Object(n) | RustChatValue::Array(n) => n,
            _ => 0,
        };
        let (children, next) = rest.split_at(len);
        fields = next;
        Some((field, children))
    })
}

pub(super) fn context(fields: &[RustChatField]) -> Result<Value, Error> {
    entries(fields)
        .map(|(field, children)| {
            Ok((
                Value::from(field.key.as_str()?),
                field.value.to_value(children)?,
            ))
        })
        .collect()
}

impl RustChatValue {
    fn to_value(&self, children: &[RustChatField]) -> Result<Value, Error> {
        Ok(match self {
            Self::Null => Value::from(()),
            Self::Bool(v) => Value::from(*v),
            Self::Signed(v) => Value::from(*v),
            Self::Unsigned(v) => Value::from(*v),
            Self::Float(v) => Value::from(*v),
            Self::String(v) => Value::from(v.as_str()?),
            Self::Array(_) => {
                return entries(children)
                    .map(|(field, nested)| field.value.to_value(nested))
                    .collect()
            }
            Self::Object(_) => return context(children),
            Self::Arguments(v) | Self::HistoryArguments(v) => {
                let text = v.as_str()?;
                if text.is_empty() {
                    return Ok(minijinja::context! {});
                }
                match serde_json::from_str::<Value>(text) {
                    Ok(args) if args.kind() == ValueKind::Map => args,
                    result if matches!(self, Self::HistoryArguments(_)) => {
                        if !result.is_ok_and(|args| args.is_none()) {
                            unsafe { rust_chat_warn_invalid_arguments(text.len()) };
                        }
                        minijinja::context! {}
                    }
                    Ok(_) => return Err(invalid("tool arguments must be a JSON object")),
                    Err(e) => return Err(invalid(e)),
                }
            }
        })
    }
}
