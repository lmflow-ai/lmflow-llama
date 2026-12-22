#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"

namespace lmflow_llama {

// Source kernel emitting a configured list of prompts as Str packets.
class PromptSource : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumOutputs() > 0) c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  ~PromptSource() noexcept(false) override = default;

  lmflow::Status Initialize(lmflow::Context& cc) override {
    prompts_.clear();
    const size_t n = cc.OptionCount("prompts");
    if (n > 0) {
      std::vector<const char*> ptrs(n, nullptr);
      const size_t got = cc.OptionArray("prompts", ptrs.data(), ptrs.size());
      const size_t count = got < ptrs.size() ? got : ptrs.size();
      for (size_t i = 0; i < count; ++i) {
        if (ptrs[i] != nullptr) prompts_.emplace_back(ptrs[i]);
      }
    }
    if (prompts_.empty() && cc.HasOption("prompt")) {
      const char* single = cc.OptionStr("prompt", "");
      if (single != nullptr && single[0] != '\0') {
        prompts_.emplace_back(single);
      }
    }
    if (prompts_.empty()) {
      return cc.Fail("PromptSource: require non-empty 'prompts' or 'prompt'");
    }
    start_ts_ = cc.OptionI64("start_ts", 0);
    step_ts_ = cc.OptionI64("step_ts", 1000);
    if (step_ts_ <= 0) {
      return cc.Fail("PromptSource: 'step_ts' must be > 0");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    index_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (index_ >= prompts_.size()) {
      cc.SourceDone();
      return lmflow::Status::Ok();
    }
    const int64_t ts = start_ts_ + static_cast<int64_t>(index_) * step_ts_;
    const std::string& prompt = prompts_[index_++];
    cc.CounterAdd("PromptSource.emitted", 1);
    cc.Emit(0, lmflow::Packet::FromStr(prompt.c_str()).At(ts));
    if (index_ >= prompts_.size()) {
      cc.SourceDone();
    }
    return lmflow::Status::Ok();
  }

 private:
  std::vector<std::string> prompts_;
  int64_t start_ts_ = 0;
  int64_t step_ts_ = 1000;
  size_t index_ = 0;
};

}  // namespace lmflow_llama
