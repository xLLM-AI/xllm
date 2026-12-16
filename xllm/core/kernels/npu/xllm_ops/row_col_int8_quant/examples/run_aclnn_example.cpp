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

#include <glog/logging.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_row_col_int8_quant.h"

namespace {

using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

class Buffer final {
 public:
  explicit Buffer(size_t bytes) : bytes_(bytes) {
    if (bytes) {
      CHECK_EQ(aclrtMalloc(&data_, bytes, ACL_MEM_MALLOC_HUGE_FIRST),
               ACL_SUCCESS);
    }
  }
  ~Buffer() {
    if (data_) {
      CHECK_EQ(aclrtFree(data_), ACL_SUCCESS);
    }
  }

  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const { return data_; }

  Descriptor tensor(aclDataType dtype, bool matrix) const {
    constexpr int64_t kShape[] = {2, 2};
    constexpr int64_t kStrides[] = {2, 1};
    const uint64_t rank = matrix ? 2 : 1;
    Descriptor result(aclCreateTensor(kShape,
                                      rank,
                                      dtype,
                                      kStrides + 2 - rank,
                                      /*offset=*/0,
                                      ACL_FORMAT_ND,
                                      kShape,
                                      rank,
                                      data_),
                      aclDestroyTensor);
    CHECK(result);
    return result;
  }

  template <typename T>
  std::vector<T> read() const {
    std::vector<T> values(bytes_ / sizeof(T));
    CHECK_EQ(
        aclrtMemcpy(
            values.data(), bytes_, data_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    return values;
  }

 private:
  void* data_ = nullptr;
  size_t bytes_;
};

void run_example(aclrtStream stream) {
  // FP16 bit patterns for [[0, 2], [-4, 0]].
  const std::array<uint16_t, 4> input{0, 0x4000, 0xc400, 0};
  Buffer x(sizeof(input)), qr(4), qc(4), r(2 * sizeof(float)),
      c(2 * sizeof(float));
  CHECK_EQ(aclrtMemcpy(x.data(),
                       sizeof(input),
                       input.data(),
                       sizeof(input),
                       ACL_MEMCPY_HOST_TO_DEVICE),
           ACL_SUCCESS);
  const auto tx = x.tensor(ACL_FLOAT16, /*matrix=*/true);
  const auto tqr = qr.tensor(ACL_INT8, /*matrix=*/true);
  const auto tqc = qc.tensor(ACL_INT8, /*matrix=*/true);
  const auto tr = r.tensor(ACL_FLOAT, /*matrix=*/false);
  const auto tc = c.tensor(ACL_FLOAT, /*matrix=*/false);

  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  CHECK_EQ(aclnnRowColInt8QuantGetWorkspaceSize(tx.get(),
                                                tqr.get(),
                                                tqc.get(),
                                                tr.get(),
                                                tc.get(),
                                                &bytes,
                                                &executor),
           0);
  Buffer workspace(bytes);
  CHECK_EQ(aclnnRowColInt8Quant(workspace.data(), bytes, executor, stream), 0);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  const std::vector<int8_t> expected{0, 127, -127, 0};
  CHECK(qr.read<int8_t>() == expected);
  CHECK(qc.read<int8_t>() == expected);
  CHECK(r.read<float>() == std::vector<float>({2, 4}));
  CHECK(c.read<float>() == std::vector<float>({4, 2}));
}

}  // namespace

int main(int argc, char** argv) {
  const int32_t device = argc > 1 ? std::stoi(argv[1]) : 0;
  aclrtStream stream = nullptr;
  CHECK_EQ(aclInit(nullptr), ACL_SUCCESS);
  CHECK_EQ(aclrtSetDevice(device), ACL_SUCCESS);
  CHECK_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
  run_example(stream);
  CHECK_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
  CHECK_EQ(aclrtResetDevice(device), ACL_SUCCESS);
  CHECK_EQ(aclFinalize(), ACL_SUCCESS);
  return 0;
}
