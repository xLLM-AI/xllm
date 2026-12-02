// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

// The public prefill API supplies normalized Q/K, FP32 gate/beta, exp2 and
// forward outputs. Training/recompute specializations are outside its contract.
#define XLLM_KDA_PREFILL_PREPARE(GATE_VALUE, SAFE_VALUE)                   \
  ASCENDC_TPL_ARGS_SEL(                                                    \
      ASCENDC_TPL_DTYPE_SEL(D_T_GATE, CHUNK_KDA_FWD_PREPARE_TPL_FP32),     \
      ASCENDC_TPL_DTYPE_SEL(D_T_BETA, CHUNK_KDA_FWD_PREPARE_TPL_FP32),     \
      ASCENDC_TPL_UINT_SEL(NORM_MODE,                                      \
                           ASCENDC_TPL_UI_LIST,                            \
                           CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY),           \
      ASCENDC_TPL_UINT_SEL(                                                \
          BETA_MODE, ASCENDC_TPL_UI_LIST, CHUNK_KDA_FWD_PREPARE_BETA_RAW), \
      ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, GATE_VALUE),    \
      ASCENDC_TPL_BOOL_SEL(USE_EXP2, 1),                                   \
      ASCENDC_TPL_BOOL_SEL(SAFE_GATE, SAFE_VALUE),                         \
      ASCENDC_TPL_UINT_SEL(OUTPUT_MODE,                                    \
                           ASCENDC_TPL_UI_LIST,                            \
                           CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD))

ASCENDC_TPL_SEL(
    XLLM_KDA_PREFILL_PREPARE(CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP, 0),
    XLLM_KDA_PREFILL_PREPARE(CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS, 0),
    XLLM_KDA_PREFILL_PREPARE(CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID, 1));

#undef XLLM_KDA_PREFILL_PREPARE
