# Source at the top of a harness, so that every run starts from the same MoE cache configuration, whatever the caller's environment holds (the user environment sets GGML_CUDA_REGISTER_HOST=1).
# Each arm sets what it tests on its own command line.
# The cache logs these variables at load ("impl: env ..."), so a leak shows in the first log.

unset LLAMA_MOE_CACHE_POLICY LLAMA_MOE_CACHE_SAMPLE LLAMA_MOE_CACHE_DIST LLAMA_MOE_CACHE_SLRU_RAMP \
      LLAMA_MOE_CACHE_DIRECT_IO LLAMA_MOE_CACHE_IN_GRAPH LLAMA_MOE_PREFETCH \
      LLAMA_MOE_PIN_MIB LLAMA_MOE_PIN_PROFILE LLAMA_MOE_PIN_ONLINE LLAMA_MOE_PIN_COUNTS LLAMA_MOE_CACHE_LOG LLAMA_MOE_CACHE_TRACE \
      LLAMA_MOE_CACHE_TRACE_BIN LLAMA_MOE_COPY_LOG LLAMA_MOE_RANDOM_ROUTING LLAMA_MOE_AMAX_SKIP LLAMA_MOE_CACHE_NONE \
      GGML_CUDA_NO_PINNED GGML_CUDA_DISABLE_FUSION GGML_CUDA_DISABLE_GRAPHS GGML_CUDA_ENABLE_UNIFIED_MEMORY \
      LLAMA_KV_ROWS_DISABLE LLAMA_GRAPH_REUSE_DISABLE

# pageable host experts and reads through mmap unless an arm asks otherwise
export GGML_CUDA_REGISTER_HOST=0
export LLAMA_MOE_CACHE_DIRECT_IO=0
