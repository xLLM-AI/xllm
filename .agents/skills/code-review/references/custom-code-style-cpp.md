# Custom Code Style: C++

C++-specific rules for xllm. Shared rules that apply to every language
(copyright headers and the online serving failure/fallback policy) are in
[custom-code-style.md](custom-code-style.md).

---

## 1. Naming Conventions

| Element          | Style                              | Example                              |
|------------------|------------------------------------|--------------------------------------|
| Namespace        | `snake_case`                       | `xllm`, `xllm::detail`              |
| Class / Struct   | `PascalCase`                       | `LlmModelImplBase`, `KVCache`       |
| Function         | `snake_case`                       | `get_input_embeddings`, `forward`    |
| Member variable  | `snake_case_` (trailing underscore)| `model_type_`, `embed_tokens_`       |
| Local variable   | `snake_case`                       | `inputs_embeds`, `kv_caches`         |
| Constant         | `k` + `PascalCase`                | `kContentLength`, `kMaxBatchSize`    |
| Enum type        | `PascalCase`                       | `EngineType`, `DeviceType`           |
| Enum value       | `ALL_CAPS`                         | `LLM`, `VLM`, `INVALID`             |
| Template param   | `PascalCase`                       | `DecoderLayerType`                   |
| Macro            | `ALL_CAPS`                         | `XLLM_CHECK`, `LOG_EVERY_N`         |
| File name        | `snake_case`                       | `llm_model_base.h`, `types.h`       |
| Header guard     | `#pragma once`                     | -                                    |

---

## 2. File & Header Rules

The copyright header requirement for new files is shared and documented in
[custom-code-style.md](custom-code-style.md).

- **No relative paths in `#include`**. Always use project-root-relative paths.

```cpp
// Good
#include "core/common/types.h"

// Bad
#include "../common/types.h"
#include "./types.h"
```

- **Remove redundant and duplicate includes**. Each header should be included exactly once, and unused includes must be cleaned up.

---

## 3. Type System & Declarations

- **Use fixed-width integers** (`int32_t`, `int64_t`) instead of plain `int`, unless the API you are calling explicitly requires `int`.

```cpp
// Good
int32_t batch_size = 16;
int64_t total_tokens = 0;

// Bad
int batch_size = 16;
```

- **Use `static_cast`** for all type conversions. Never use C-style casts.

```cpp
// Good
auto len = static_cast<int32_t>(vec.size());

// Bad
auto len = (int32_t)vec.size();
```

- **Do not use `auto` for simple/primitive types**. `auto` is acceptable for complex types (iterators, lambdas, template-deduced types) but not for `int32_t`, `float`, `bool`, `std::string`, etc.

```cpp
// Good
int32_t count = 0;
auto it = map.find(key);  // complex iterator type, auto is fine

// Bad
auto count = 0;
auto name = std::string("model");
```

- **Use `using` instead of `typedef`** for type aliases. Prefer aliases for complex types to improve readability.

```cpp
// Good
using TensorVec = std::vector<torch::Tensor>;
using CallbackFn = std::function<void(int32_t)>;

// Bad
typedef std::vector<torch::Tensor> TensorVec;
```

- **Use a descriptively named `bool` for exactly two states.** For a closed
  domain of three or more mutually exclusive states, use a scoped enumeration
  (`enum class`) with one enumerator per state. Scoped enumerations prevent
  implicit conversion to integral types.

```cpp
// Good
bool is_ready = false;
enum class DeviceType : int8_t { CPU = 0, CUDA = 1, NPU = 2 };

// Bad
enum DeviceType { CPU = 0, CUDA = 1, NPU = 2 };
```

- **Use `nullptr`** instead of `NULL` or `0` for null pointers.

- **Choose the right container**: use `std::unordered_map` / `std::unordered_set` when key ordering is irrelevant (O(1) average lookup). Use `std::map` / `std::set` only when sorted iteration or key ordering is required.

---

## 4. Class Design

- **Mark classes `final`** if they are not designed to be inherited from.

```cpp
// Good
class TokenizerConfig final { ... };

// Bad – class has no virtual functions and is not intended as a base
class TokenizerConfig { ... };
```

- **Use `explicit`** on any constructor that can be invoked with a single argument. This includes multi-parameter constructors where all parameters except the first have default values.

```cpp
// Good
explicit ModelArgs(const std::string& path, int32_t num_layers = 12);

// Bad – allows implicit conversion from std::string
ModelArgs(const std::string& path, int32_t num_layers = 12);
```

- **Use `override`** when overriding virtual functions in derived classes. Never repeat the `virtual` keyword on overrides.

```cpp
// Good
ModelOutput forward(torch::Tensor tokens, ...) override;

// Bad – missing override
ModelOutput forward(torch::Tensor tokens, ...);

// Bad – redundant virtual on override
virtual ModelOutput forward(torch::Tensor tokens, ...) override;

// Bad – missing override (virtual-only in derived class)
virtual ModelOutput forward(torch::Tensor tokens, ...);
```

- **Structs must not have member functions**. If you need methods, use a `class`. Structs are for plain data aggregation only.

---

## 5. Memory & Resource Management

- **Avoid raw pointers**. Prefer smart pointers (`std::unique_ptr`, `std::shared_ptr`) for ownership semantics.
  - Use `std::unique_ptr` by default (sole ownership).
  - Use `std::shared_ptr` only when shared ownership is genuinely needed.
  - Raw pointers are acceptable only for non-owning references where the lifetime is clearly managed elsewhere.

### Move & Copy Semantics

- **Never write `std::move()` on a `const&` (or otherwise const) value.** `std::move(x)` where `x` is `const T&` produces a `const T&&`, which binds to the **copy** constructor, not the move constructor. It compiles, looks like a move, and silently deep-copies. This is the exact bug that made `Request`/`RequestState` construction copy their whole payload. `clang-tidy`'s `performance-move-const-arg` flags it.

```cpp
// Bad – silently copies: the parameter is const&, so std::move binds to the
//       copy constructor.
Request(const RequestState& state) : state_(std::move(state)) {}

// Good – sink parameter: take by value, then std::move into the member. The
//        CALLER decides copy vs move (pass an lvalue to copy, std::move to move).
Request(RequestState state) : state_(std::move(state)) {}
```

- **Sink parameters go by value.** If a constructor/setter/function stores (retains) its argument, take it **by value** and `std::move` it into the member. Do not take it by `const&` and copy, and do not take it by `const&` and `std::move` (see above). Reserve `const&` for parameters you only read and do not retain.

- **Make callers move.** When you hand an owned local to a sink parameter and do not use it afterwards, pass `std::move(local)`. Leaving it as an lvalue silently deep-copies.

- **Prefer making expensive-to-copy domain types move-only.** For heavy aggregates where a copy is almost always a bug, `= delete` the copy constructor/assignment and expose an explicit `clone()` for the rare intentional copy. An accidental copy then becomes a compile error instead of a silent performance cliff.

---

## 6. Scoping & Visibility

- **File-local functions and variables** (used only within a single `.cpp` file) must be placed in an **anonymous namespace**.

```cpp
namespace {
int32_t compute_padding(int32_t seq_len, int32_t alignment) {
  return (alignment - seq_len % alignment) % alignment;
}
}  // namespace
```

---

## 7. Torch & Framework API Usage

- **Use `torch::` namespace** instead of `at::` or `c10::` wherever possible. Prefer the highest-level PyTorch C++ API.

```cpp
// Good
torch::Tensor output = torch::zeros({batch_size, hidden_dim});

// Bad
at::Tensor output = at::zeros({batch_size, hidden_dim});
c10::optional<torch::Tensor> mask = c10::nullopt;  // use std::optional
```

- **Use `CHECK`** (glog) instead of `TORCH_CHECK` for assertions.

```cpp
// Good
CHECK(tensor.is_contiguous()) << "Input tensor must be contiguous";

// Bad
TORCH_CHECK(tensor.is_contiguous(), "Input tensor must be contiguous");
```

- **Use `LOG(FATAL)`** for unrecoverable errors instead of throwing `std::runtime_error`.

```cpp
// Good
LOG(FATAL) << "Unsupported model type: " << model_type;

// Bad
throw std::runtime_error("Unsupported model type: " + model_type);
```

---

## 8. Code Style & Control Flow

- **Always run clang-format 20.1.6** (`clang-format -i`) with the repo-root `.clang-format` on every edited C++ file (`.h`, `.hpp`, `.c`, `.cc`, `.cpp`, `.cu`) before considering the change done. Include order and wrapping are part of this step; do not wait for review to catch them.

- **Always use braces `{}`** with `if`, `while`, `for`, even for single-line bodies.

```cpp
// Good
if (x > 0) {
  return x;
}

// Bad
if (x > 0) return x;
```

- **Avoid `if` inside `for` loops** when possible. Prefer filtering the data beforehand or restructuring the logic (e.g., early `continue`, separate loops, `std::copy_if`).

- **Define variables close to first use**. Do not declare all variables at the top of a function.

- **Annotate constant arguments** with a comment indicating the parameter name when calling functions or constructors.

```cpp
// Good
auto layer = DecoderLayer(/*hidden_size=*/4096, /*num_heads=*/32);

// Bad
auto layer = DecoderLayer(4096, 32);
```

- **Prefer lambdas over `std::bind`**. Lambdas have explicit capture lists and parameter types. When a parameter is unused, annotate it with `/*unused*/`.

```cpp
// Good
auto fn = [this](const etcd::Response& response, uint64_t prefix_len) {
  handle_watch(response, prefix_len);
};
[](void* /*unused*/) { request_in_metric(nullptr); }

// Bad
auto fn = std::bind(&MyClass::handle_watch, this,
                    std::placeholders::_1, std::placeholders::_2);
std::bind(request_in_metric, nullptr)
```

---

## 9. STL Best Practices

- **Always `reserve()` before filling a `std::vector`** when the size is known or can be estimated.

```cpp
// Good
std::vector<torch::Tensor> outputs;
outputs.reserve(num_layers);
for (int32_t i = 0; i < num_layers; ++i) {
  outputs.emplace_back(compute_layer(i));
}

// Bad – causes multiple reallocations
std::vector<torch::Tensor> outputs;
for (int32_t i = 0; i < num_layers; ++i) {
  outputs.push_back(compute_layer(i));
}
```

- **Prefer `emplace_back`** over `push_back` to construct elements in-place and avoid unnecessary copies.

---

## 10. Global Flags

- **Do not use `FLAGS_` global variables**. Prefer passing configuration through constructor parameters or config structs.
- **Register new flags in their config category**. When adding a flag under `xllm/core/framework/config/`, add it to that config class's `option_category()` so `core/framework/config/help_formatter.h` can print it in `--help`.
- **Document new gflags in the CLI reference**. When adding a gflag under `xllm/core/framework/config/`, update both `docs/src/content/docs/en/cli_reference.md` and `docs/src/content/docs/zh/cli_reference.md`: add the flag to the section for its config class with its type, default, and description.
- **Keep config defaults explicit**. Primitive `PROPERTY` fields such as `bool`, `int32_t`, `int64_t`, and `double` must keep an in-class default matching the corresponding `DEFINE_*` default.
