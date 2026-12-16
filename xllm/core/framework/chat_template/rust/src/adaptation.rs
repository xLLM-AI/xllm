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

use super::invalid;
use minijinja::{context, Error, Template, Value};
use serde_json::{json, Value as Json};

// Detect missing capabilities once when compiling the template. Only rewrite
// the messages if a request actually uses one of those capabilities.
#[derive(Default)]
pub(super) struct Adaptation {
    typed_text: bool,
    merge_system: bool,
    // None means the template renders tool definitions itself. An empty
    // example still requires injecting the definitions into the system turn.
    tool_example: Option<String>,
    encode_calls: bool,
    encode_responses: bool,
}

fn text_part(text: &str) -> Json {
    json!({"type": "text", "text": text})
}

fn wrap_text(message: &mut Json) {
    if let Some(text) = message["content"].as_str() {
        message["content"] = json!([text_part(text)]);
    }
}

fn encode_tool_calls(message: &mut Json) -> Result<(), Error> {
    let mut calls = message
        .as_object_mut()
        .and_then(|fields| fields.shift_remove("tool_calls"))
        .ok_or_else(|| invalid("missing tool_calls"))?;
    for call in calls
        .as_array_mut()
        .ok_or_else(|| invalid("expected a tool call array"))?
    {
        let mut function = call
            .get_mut("function")
            .filter(|f| f.is_object())
            .ok_or_else(|| invalid("expected a tool call function"))?
            .take();
        if let Some(id) = call.get("id") {
            function["id"] = id.clone();
        }
        *call = function;
    }
    let mut body = json!({"tool_calls": calls});
    if !message["content"].is_null() {
        body["content"] = message["content"].take();
    }
    message["content"] = serde_json::to_string_pretty(&body).map_err(invalid)?.into();
    Ok(())
}

fn encode_response(message: &mut Json) -> Result<(), Error> {
    let mut response = json!({});
    if let Some(name) = message.get("name") {
        response["tool"] = name.clone();
    }
    response["content"] = message["content"].take();
    if let Some(id) = message.get("tool_call_id") {
        response["tool_call_id"] = id.clone();
    }
    let body = json!({"tool_response": response});
    message["role"] = "user".into();
    message["content"] = serde_json::to_string_pretty(&body).map_err(invalid)?.into();
    Ok(())
}

impl Adaptation {
    pub(super) fn detect(template: &Template<'_, '_>) -> Result<Self, Error> {
        let probe = |messages: Json, tools: Json, generate: bool| {
            template
                .render(context! {
                    messages, tools, add_generation_prompt => generate,
                    bos_token => "", eos_token => "", pad_token => "",
                })
                .ok()
        };
        let user = json!({"role": "user", "content": "xllm_user"});
        let plain = probe(json!([user]), json!([]), false);
        let typed_text = !plain.is_some_and(|s| s.contains("xllm_user"));
        let message = |role: &str, text: &str| {
            let content = if typed_text {
                json!([text_part(text)])
            } else {
                json!(text)
            };
            json!({"role": role, "content": content})
        };
        let user = message("user", "xllm_user");
        // Partial templates may require request-specific variables. Leave their
        // inputs alone if even an ordinary user turn cannot be characterized.
        if typed_text
            && !probe(json!([user]), json!([]), false).is_some_and(|s| s.contains("xllm_user"))
        {
            return Ok(Self::default());
        }
        let system = message("system", "xllm_system");
        let merge_system = !probe(json!([system, user]), json!([]), false)
            .is_some_and(|s| s.contains("xllm_system"));

        let tools = json!([{
            "type": "function",
            "function": {
                "name": "xllm_tool",
                "description": "Example",
                "parameters": {"type": "object", "properties": {}}
            }
        }]);
        let supports_tools =
            probe(json!([user]), tools, false).is_some_and(|s| s.contains("xllm_tool"));
        let mut assistant = message("assistant", "");
        assistant["tool_calls"] = json!([{
            "id": "call_1___",
            "type": "function",
            "function": {"name": "tool_name", "arguments": {"arg1": "some_value"}}
        }]);
        let rendered = probe(json!([user, assistant]), json!([]), false);
        let encode_calls = !rendered.as_ref().is_some_and(|s| s.contains("some_value"));
        let mut response = message("tool", "xllm_result");
        response["tool_call_id"] = json!("call_1___");
        let encode_responses = encode_calls
            || !probe(json!([user, assistant, response]), json!([]), false)
                .is_some_and(|s| s.contains("xllm_result"));

        let tool_example = if supports_tools {
            None
        } else {
            // Keep the model's own assistant delimiters around the example.
            let completion = if encode_calls {
                assistant["content"] = Json::Null;
                encode_tool_calls(&mut assistant)?;
                if typed_text {
                    wrap_text(&mut assistant);
                }
                probe(json!([user, assistant]), json!([]), false)
            } else {
                rendered
            };
            let prefix = probe(json!([user]), json!([]), true).unwrap_or_default();
            Some(
                completion
                    .and_then(|s| s.strip_prefix(&prefix).map(str::to_owned))
                    .filter(|s| s.contains("some_value"))
                    .unwrap_or_default(),
            )
        };
        Ok(Self {
            typed_text,
            merge_system,
            tool_example,
            encode_calls,
            encode_responses,
        })
    }

    fn needs_rewrite(&self, messages: &Value) -> Result<bool, Error> {
        if !self.merge_system && !self.typed_text && !self.encode_calls && !self.encode_responses {
            return Ok(false);
        }
        for msg in messages.try_iter()? {
            let role = msg.get_attr("role")?;
            if (self.merge_system && role.as_str() == Some("system"))
                || (self.encode_responses && role.as_str() == Some("tool"))
                || (self.encode_calls && !msg.get_attr("tool_calls")?.is_undefined())
                || (self.typed_text && msg.get_attr("content")?.as_str().is_some())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn prepare(&self, context: Value) -> Result<Value, Error> {
        let messages = context.get_attr("messages")?;
        let example = match &self.tool_example {
            Some(example) if context.get_attr("tools")?.is_true() => Some(example),
            _ => None,
        };
        if example.is_none() && !self.needs_rewrite(&messages)? {
            return Ok(context);
        }
        let mut messages = messages
            .try_iter()?
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .map_err(invalid)?;
        if let Some(example) = example {
            inject_tools(&mut messages, &context, example)?;
        }
        let mut result = Vec::with_capacity(messages.len());
        let mut system = Vec::new();
        for mut msg in messages {
            if self.encode_calls && !msg["tool_calls"].is_null() {
                encode_tool_calls(&mut msg)?;
            }
            if self.encode_responses && msg["role"] == "tool" {
                encode_response(&mut msg)?;
            }
            if self.merge_system && msg["role"] == "system" {
                system.push(msg["content"].take());
                continue;
            }
            if !system.is_empty() {
                if msg["role"] == "user" {
                    let content = msg["content"].take();
                    system.push(content);
                    msg["content"] = merge_content(std::mem::take(&mut system));
                } else {
                    result.push(
                        json!({"role": "user", "content": merge_content(std::mem::take(&mut system))}),
                    );
                }
            }
            result.push(msg);
        }
        if !system.is_empty() {
            result.push(json!({"role": "user", "content": merge_content(system)}));
        }
        if self.typed_text {
            for msg in &mut result {
                wrap_text(msg);
            }
        }
        Ok(context! {messages => result, ..context})
    }
}

fn inject_tools(messages: &mut Vec<Json>, context: &Value, example: &str) -> Result<(), Error> {
    let tools = serde_json::to_string_pretty(&context.get_attr("tools")?).map_err(invalid)?;
    let mut text =
        format!("You can call any of the following tools to satisfy the user's requests: {tools}");

    let eos = context.get_attr("eos_token")?;
    let example = example.trim_end();
    let example = example
        .strip_suffix(eos.as_str().unwrap_or_default())
        .unwrap_or(example);
    if !example.is_empty() {
        text.push_str(&format!("\n\nExample tool call syntax:\n\n{example}\n\n"));
    }
    if let Some(system) = messages.first_mut().filter(|m| m["role"] == "system") {
        if let Some(parts) = system["content"].as_array_mut() {
            parts.push(text_part(&text));
        } else {
            let previous = system["content"].as_str().unwrap_or_default();
            system["content"] = format!("{previous}\n\n{text}").into();
        }
    } else {
        messages.insert(0, json!({"role": "system", "content": text}));
    }
    Ok(())
}

fn merge_content(parts: Vec<Json>) -> Json {
    if parts.iter().all(Json::is_string) {
        return parts
            .iter()
            .filter_map(Json::as_str)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
            .into();
    }
    let mut blocks = Vec::new();
    for part in parts {
        match part {
            Json::Array(items) => blocks.extend(items),
            Json::String(text) => blocks.push(text_part(&text)),
            _ => {}
        }
    }
    Json::Array(blocks)
}
