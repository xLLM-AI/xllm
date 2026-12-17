// copied from https://github.com/mlc-ai/tokenizers-cpp/blob/v0.1.1/rust/src/lib.rs

use std::ffi::{c_char, CStr};
use std::{fs, ptr, slice};
use tokenizers::{Result, Tokenizer};

// Keep in sync with FastTokenizerImpl in core/framework/tokenizer/fast_tokenizer_impl.h.
const HF: i32 = 0;
const FASTOKENS: i32 = 1;

enum TokenizerImpl {
    Hf(Tokenizer),
    Fastokens(fastokens::Tokenizer),
}

impl TokenizerImpl {
    fn load(path: &CStr, requested: Option<i32>, keep_json_settings: bool) -> Result<Self> {
        let bytes = fs::read(path.to_str()?)?;
        match requested {
            Some(HF) => {}
            Some(FASTOKENS) => return Self::load_fastokens(&bytes, keep_json_settings),
            Some(_) => return Err("Invalid fast tokenizer implementation".into()),
            None => match Self::load_fastokens(&bytes, keep_json_settings) {
                Ok(tokenizer) => return Ok(tokenizer),
                Err(error) => eprintln!(
                    "Fastokens cannot load {:?}: {}. Falling back to HF.",
                    path, error
                ),
            },
        }

        // The engine owns padding and truncation. The gateway honors both
        // policies from the same tokenizer.json, including after fallback.
        let mut tokenizer = Tokenizer::from_bytes(bytes)?;
        if !keep_json_settings {
            tokenizer.with_padding(None);
            tokenizer.with_truncation(None)?;
        }
        Ok(Self::Hf(tokenizer))
    }

    fn load_fastokens(bytes: &[u8], keep_json_settings: bool) -> Result<Self> {
        // from_file would also merge added tokens from tokenizer_config.json.
        let json: serde_json::Value = serde_json::from_slice(bytes)?;
        if json["model"]["type"] != "BPE" {
            return Err("Fastokens requires a BPE tokenizer.json".into());
        }
        let mut tokenizer = fastokens::Tokenizer::from_json(json)?;
        if !keep_json_settings {
            tokenizer.set_padding(None);
            tokenizer.set_truncation(None);
        }
        Ok(Self::Fastokens(tokenizer))
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::Hf(t) => Ok(t.encode(text, add_special_tokens)?.get_ids().to_vec()),
            Self::Fastokens(t) => Ok(t.encode_with_special_tokens(text, add_special_tokens)?),
        }
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match self {
            Self::Hf(t) => t.decode(ids, skip_special_tokens),
            // HF joins tokens with spaces when tokenizer.json has no decoder.
            Self::Fastokens(t) if t.decoder().is_none() => Ok(ids
                .iter()
                .copied()
                .filter(|&id| !skip_special_tokens || !t.is_special_token(id))
                .filter_map(|id| t.id_to_token(id))
                .collect::<Vec<_>>()
                .join(" ")),
            Self::Fastokens(t) => Ok(t.decode(ids, skip_special_tokens)?),
        }
    }
}

pub struct TokenizerWrapper {
    tokenizer: TokenizerImpl,
    decode_str: String,
    id_to_token_result: String,
}

#[repr(C)]
#[derive(Default)]
pub struct TokenizerEncodeResult {
    token_ids: *mut u32,
    len: usize,
}

impl From<Vec<u32>> for TokenizerEncodeResult {
    fn from(ids: Vec<u32>) -> Self {
        Self {
            len: ids.len(),
            token_ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
        }
    }
}

// Empty C++ views can have a null data pointer, unlike Rust slices.
unsafe fn input_slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    }
}

#[no_mangle]
extern "C" fn tokenizers_new_from_path(
    path: *const c_char,
    keep_json_settings: i32,
) -> *mut TokenizerWrapper {
    new_from_path(path, None, keep_json_settings)
}

#[no_mangle]
extern "C" fn tokenizers_new_from_path_with_impl(
    path: *const c_char,
    impl_id: i32,
    keep_json_settings: i32,
) -> *mut TokenizerWrapper {
    new_from_path(path, Some(impl_id), keep_json_settings)
}

fn new_from_path(
    path: *const c_char,
    requested: Option<i32>,
    keep_json_settings: i32,
) -> *mut TokenizerWrapper {
    let path = unsafe { CStr::from_ptr(path) };
    match TokenizerImpl::load(path, requested, keep_json_settings != 0) {
        Ok(tokenizer) => Box::into_raw(Box::new(TokenizerWrapper {
            tokenizer,
            decode_str: String::new(),
            id_to_token_result: String::new(),
        })),
        Err(error) => {
            eprintln!("Failed to load tokenizer {:?}: {}", path, error);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_get_impl(handle: *const TokenizerWrapper) -> i32 {
    match unsafe { &(*handle).tokenizer } {
        TokenizerImpl::Hf(_) => HF,
        TokenizerImpl::Fastokens(_) => FASTOKENS,
    }
}

#[no_mangle]
extern "C" fn tokenizers_valid_utf8_prefix(data: *const u8, len: usize) -> usize {
    let input = unsafe { input_slice(data, len) };
    simdutf8::compat::from_utf8(input).map_or_else(|err| err.valid_up_to(), |_| len)
}

#[no_mangle]
extern "C" fn tokenizers_encode(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) -> i32 {
    let input = unsafe { input_slice(input_cstr, len) };
    let tokenizer = unsafe { &(*handle).tokenizer };
    let result = simdutf8::compat::from_utf8(input)
        .map_err(Into::into)
        .and_then(|text| tokenizer.encode(text, add_special_tokens != 0));
    store_encoding(result, unsafe { &mut *out_result })
}

// SAFETY: the caller must pass the unchanged bytes of a successful UTF-8 render.
#[no_mangle]
unsafe extern "C" fn tokenizers_encode_validated_utf8(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) -> i32 {
    let text = std::str::from_utf8_unchecked(input_slice(input_cstr, len));
    let result = (*handle).tokenizer.encode(text, add_special_tokens != 0);
    store_encoding(result, &mut *out_result)
}

fn store_encoding(result: Result<Vec<u32>>, out: &mut TokenizerEncodeResult) -> i32 {
    match result {
        Ok(ids) => {
            *out = ids.into();
            1
        }
        Err(error) => {
            eprintln!("Tokenizer encode failed: {}", error);
            *out = TokenizerEncodeResult::default();
            0
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_parallel_batch_encode_enabled() -> i32 {
    i32::from(
        tokenizers::utils::parallelism::get_parallelism()
            && tokenizers::utils::parallelism::current_num_threads() > 1,
    )
}

#[no_mangle]
extern "C" fn tokenizers_encode_batch(
    handle: *mut TokenizerWrapper,
    input_cstr: *const *const u8,
    input_len: *const usize,
    num_seqs: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) -> i32 {
    unsafe {
        let tokenizer = match &(*handle).tokenizer {
            TokenizerImpl::Hf(t) => t,
            TokenizerImpl::Fastokens(_) => return 0,
        };
        let mut texts = Vec::with_capacity(num_seqs);
        for i in 0..num_seqs {
            let input = input_slice(*input_cstr.add(i), *input_len.add(i));
            let Ok(text) = simdutf8::compat::from_utf8(input) else {
                return 0;
            };
            texts.push(text);
        }
        let Ok(batch) = tokenizer.encode_batch(texts, add_special_tokens != 0) else {
            return 0;
        };
        for (i, encoded) in batch.into_iter().enumerate() {
            *out_result.add(i) = encoded.get_ids().to_vec().into();
        }
        1
    }
}

#[no_mangle]
extern "C" fn tokenizers_free_encode_results(results: *mut TokenizerEncodeResult, num_seqs: usize) {
    unsafe {
        if results.is_null() || num_seqs == 0 {
            return;
        }
        let slice = std::slice::from_raw_parts_mut(results, num_seqs);
        for result in &mut *slice {
            if !result.token_ids.is_null() {
                drop(Box::from_raw(std::slice::from_raw_parts_mut(
                    result.token_ids,
                    result.len,
                )));
                result.token_ids = std::ptr::null_mut();
            }
            result.len = 0;
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode(
    handle: *mut TokenizerWrapper,
    input_ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
    out_cstr: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        let ids = input_slice(input_ids, len);
        let wrapper = &mut *handle;
        match wrapper.tokenizer.decode(ids, skip_special_tokens != 0) {
            Ok(text) => wrapper.decode_str = text,
            Err(error) => {
                eprintln!("Tokenizer decode failed: {}", error);
                return 0;
            }
        }
        *out_cstr = wrapper.decode_str.as_ptr();
        *out_len = wrapper.decode_str.len();
        1
    }
}

#[no_mangle]
extern "C" fn tokenizers_free(wrapper: *mut TokenizerWrapper) {
    unsafe {
        drop(Box::from_raw(wrapper));
    }
}

#[no_mangle]
extern "C" fn tokenizers_get_vocab_size(handle: *mut TokenizerWrapper, size: *mut usize) {
    unsafe {
        *size = match &(*handle).tokenizer {
            TokenizerImpl::Hf(t) => t.get_vocab_size(true),
            TokenizerImpl::Fastokens(t) => t.vocab_size(),
        };
    }
}

#[no_mangle]
extern "C" fn tokenizers_id_to_token(
    handle: *mut TokenizerWrapper,
    id: u32,
    out_cstr: *mut *const u8,
    out_len: *mut usize,
) {
    unsafe {
        let wrapper = &mut *handle;
        let token = match &wrapper.tokenizer {
            TokenizerImpl::Hf(t) => {
                wrapper.id_to_token_result = t.id_to_token(id).unwrap_or_default();
                wrapper.id_to_token_result.as_str()
            }
            TokenizerImpl::Fastokens(t) => t.id_to_token(id).unwrap_or_default(),
        };
        *out_cstr = token.as_ptr();
        *out_len = token.len();
    }
}

#[no_mangle]
extern "C" fn tokenizers_token_to_id(
    handle: *mut TokenizerWrapper,
    token: *const u8,
    len: usize,
    out_id: *mut i32,
) {
    unsafe {
        let token: &str = &String::from_utf8_lossy(input_slice(token, len));
        let id = match &(*handle).tokenizer {
            TokenizerImpl::Hf(t) => t.token_to_id(token),
            TokenizerImpl::Fastokens(t) => t.token_to_id(token),
        };
        *out_id = match id {
            Some(id) => id as i32,
            None => -1,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::tokenizers_parallel_batch_encode_enabled;
    use tokenizers::utils::parallelism::{current_num_threads, get_parallelism, set_parallelism};

    #[test]
    fn parallel_batch_encoding_follows_runtime_override() {
        let previous = get_parallelism();
        set_parallelism(false);
        assert_eq!(tokenizers_parallel_batch_encode_enabled(), 0);
        set_parallelism(true);
        assert_eq!(
            tokenizers_parallel_batch_encode_enabled(),
            i32::from(current_num_threads() > 1),
        );
        set_parallelism(previous);
    }
}
