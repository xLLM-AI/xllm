#pragma once

// The C API
#ifdef __cplusplus
extern "C" {
#endif

// The C interface to the Rust tokenizer implementations
// ported from https://github.com/mlc-ai/tokenizers-cpp
#include <stddef.h>
#include <stdint.h>

typedef void* TokenizerHandle;

typedef struct {
  uint32_t* token_ids;
  size_t len;
} TokenizerEncodeResult;

// Try Fastokens, then HF. The gateway preserves the exported JSON settings.
TokenizerHandle tokenizers_new_from_path(const char* path,
                                         int32_t keep_json_settings);

// Load a specific implementation without fallback for clones and comparisons.
TokenizerHandle tokenizers_new_from_path_with_impl(const char* path,
                                                   int32_t impl,
                                                   int32_t keep_json_settings);

int32_t tokenizers_get_impl(TokenizerHandle handle);

// Number of bytes before the first invalid or incomplete UTF-8 character.
size_t tokenizers_valid_utf8_prefix(const char* data, size_t len);

// Returns 1 on success or 0 on error, with an empty result.
int32_t tokenizers_encode(TokenizerHandle handle,
                          const char* data,
                          size_t len,
                          int add_special_token,
                          TokenizerEncodeResult* result);

// Requires valid UTF-8. Use tokenizers_encode for arbitrary input.
int32_t tokenizers_encode_validated_utf8(TokenizerHandle handle,
                                         const char* data,
                                         size_t len,
                                         int add_special_token,
                                         TokenizerEncodeResult* result);

int32_t tokenizers_parallel_batch_encode_enabled(void);

// Returns 0 without allocating results if the batch cannot be encoded.
int32_t tokenizers_encode_batch(TokenizerHandle handle,
                                const char* const* data,
                                const size_t* lengths,
                                size_t num_seqs,
                                int add_special_tokens,
                                TokenizerEncodeResult* results);

// Returns 1 on success. The handle owns the returned bytes.
int32_t tokenizers_decode(TokenizerHandle handle,
                          const uint32_t* data,
                          size_t len,
                          int skip_special_tokens,
                          const char** decode_data,
                          size_t* decode_len);

void tokenizers_id_to_token(TokenizerHandle handle,
                            uint32_t id,
                            const char** data,
                            size_t* len);

// tokenizers_token_to_id stores -1 to *id if the token is not in the vocab
void tokenizers_token_to_id(TokenizerHandle handle,
                            const char* token,
                            size_t len,
                            int32_t* id);

void tokenizers_free(TokenizerHandle handle);

void tokenizers_get_vocab_size(TokenizerHandle handle, size_t* size);

void tokenizers_free_encode_results(TokenizerEncodeResult* results,
                                    size_t num_seqs);

#ifdef __cplusplus
}
#endif
