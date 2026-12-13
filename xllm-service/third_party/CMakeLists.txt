include("${XLLM_ROOT}/cmake/cpprestsdk.cmake")
# The shared cpprestsdk uses C++20 lambda captures in its public PPLX headers.
target_compile_features(cpprest PUBLIC cxx_std_20)
set(CPPREST_LIB cpprest)
add_subdirectory("${XLLM_THIRD_PARTY_DIR}/etcd_cpp_apiv3" etcd_cpp_apiv3)
add_subdirectory("${XLLM_THIRD_PARTY_DIR}/brpc" brpc)
add_subdirectory("${XLLM_THIRD_PARTY_DIR}/minja" minja)
add_subdirectory("${XLLM_THIRD_PARTY_DIR}/sentencepiece" sentencepiece)
add_subdirectory("${XLLM_THIRD_PARTY_DIR}/xxHash" xxHash)
