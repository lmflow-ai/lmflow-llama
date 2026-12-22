#pragma once

#include <cstdlib>
#include <mutex>

#include "llama.h"

namespace lmflow_llama {

inline void QuietLogCallback(enum ggml_log_level level, const char* text,
                             void* /*user_data*/) {
  if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
    std::fputs(text, stderr);
  }
}

// One-time process-wide llama.cpp backend initialization.
inline void EnsureLlamaBackendInit() {
  static std::once_flag once;
  std::call_once(once, []() {
    const char* verbose = std::getenv("LMFLOW_LLAMA_VERBOSE");
    if (verbose == nullptr || verbose[0] == '\0' || verbose[0] == '0') {
      llama_log_set(QuietLogCallback, nullptr);
    }
    llama_backend_init();
  });
}

}  // namespace lmflow_llama
