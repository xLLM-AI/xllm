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

mod adaptation;
mod generation;
mod input;

use input::RustChatField;

use chrono::Local;
use minijinja::value::{Kwargs, ViaDeserialize};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::Value as Json;
use serde_json_fmt::JsonFormat;
use std::ffi::c_void;
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice, str};

fn invalid(message: impl ToString) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.to_string())
}

// Transformers uses json.dumps, including its spaces and literal HTML characters.
// MiniJinja's built-in HTML-safe filter changes the bytes seen by the tokenizer.
fn tojson(
    ViaDeserialize(mut value): ViaDeserialize<Json>,
    kwargs: Kwargs,
) -> Result<String, Error> {
    let ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    if kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false) {
        value.sort_all_objects();
    }
    let indent = match kwargs.get::<Option<ViaDeserialize<Json>>>("indent")? {
        None => None,
        Some(ViaDeserialize(Json::String(s))) => Some(s),
        Some(ViaDeserialize(Json::Bool(b))) => Some(" ".repeat(usize::from(b))),
        Some(ViaDeserialize(n)) => {
            let count = n
                .as_i64()
                .ok_or_else(|| invalid("invalid JSON indentation"))?;
            Some(" ".repeat(count.max(0) as usize))
        }
    };
    let (comma, colon) = kwargs
        .get::<Option<ViaDeserialize<(String, String)>>>("separators")?
        .map(|pair| pair.0)
        .unwrap_or_else(|| {
            let comma = if indent.is_some() { "," } else { ", " };
            (comma.to_owned(), ": ".to_owned())
        });
    kwargs.assert_all_used()?;
    JsonFormat::new()
        .indent(indent)
        .map_err(invalid)?
        .comma(comma)
        .map_err(invalid)?
        .colon(colon)
        .map_err(invalid)?
        .ascii(ascii)
        .format_to_string(&value)
        .map_err(invalid)
}

pub struct RustChatRenderer {
    env: Environment<'static>,
    adaptation: adaptation::Adaptation,
}

fn compile(source: &str) -> Result<RustChatRenderer, Error> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", tojson);
    for name in ["length", "count"] {
        env.add_filter(name, |value: &Value| {
            if value.is_undefined() {
                Ok(0)
            } else {
                minijinja::filters::length(value)
            }
        });
    }
    env.add_function("raise_exception", |message: String| -> Result<(), Error> {
        Err(invalid(message))
    });
    env.add_function("strftime_now", |format: String| {
        use std::fmt::Write;
        let mut result = String::new();
        write!(result, "{}", Local::now().format(&format))
            .map_err(|_| invalid("invalid strftime_now format"))?;
        Ok::<_, Error>(result)
    });
    env.add_function("__hf_generation", generation::render_generation);
    env.add_template_owned(
        "chat",
        generation::rewrite_generation_blocks(source.to_owned())?,
    )?;
    let adaptation = adaptation::Adaptation::detect(&env.get_template("chat")?)?;
    Ok(RustChatRenderer { env, adaptation })
}

#[repr(C)]
pub struct RustChatBuffer {
    data: *mut u8,
    len: usize,
}

impl From<String> for RustChatBuffer {
    fn from(text: String) -> Self {
        let len = text.len();
        let data = Box::into_raw(text.into_bytes().into_boxed_slice()) as *mut u8;
        Self { data, len }
    }
}

// No panic may unwind into C++. Pointers are provided by MiniJinjaRenderer,
// which owns the compiled environment for the lifetime of all render calls.
#[no_mangle]
pub unsafe extern "C" fn rust_chat_compile(
    source: *const u8,
    len: usize,
    error: &mut RustChatBuffer,
) -> *mut RustChatRenderer {
    let result = catch_unwind(|| {
        let source = str::from_utf8(slice::from_raw_parts(source, len)).map_err(invalid)?;
        compile(source)
    });
    match result {
        Ok(Ok(env)) => return Box::into_raw(Box::new(env)),
        Ok(Err(e)) => *error = e.to_string().into(),
        Err(_) => *error = String::from("panic while compiling chat template").into(),
    }
    ptr::null_mut()
}

#[repr(C)]
pub struct RustChatWriter {
    context: *mut c_void,
    append: unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool,
}

impl Write for RustChatWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // The caller owns the string and copies the entire chunk during this call.
        if unsafe { (self.append)(self.context, bytes.as_ptr(), bytes.len()) } {
            Ok(bytes.len())
        } else {
            Err(io::Error::other("failed to append chat template output"))
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_chat_render_to(
    renderer: &RustChatRenderer,
    fields: *const RustChatField,
    len: usize,
    writer: RustChatWriter,
    error: &mut RustChatBuffer,
) -> bool {
    let rendered = catch_unwind(AssertUnwindSafe(|| {
        let context = input::context(slice::from_raw_parts(fields, len))?;
        let context = renderer.adaptation.prepare(context)?;
        renderer
            .env
            .get_template("chat")?
            .render_captured_to(context, writer)
            .map(|_| ())
    }));
    match rendered {
        Ok(Ok(())) => return true,
        Ok(Err(e)) => *error = e.to_string().into(),
        Err(_) => *error = String::from("panic while rendering chat template").into(),
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn rust_chat_buffer_free(buffer: RustChatBuffer) {
    drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
        buffer.data,
        buffer.len,
    )));
}

#[no_mangle]
pub unsafe extern "C" fn rust_chat_renderer_free(renderer: *mut RustChatRenderer) {
    drop(Box::from_raw(renderer));
}
