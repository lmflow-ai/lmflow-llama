#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#include "json_util.hpp"
#include "lmflow/flow.hpp"

namespace lmflow_llama {

// Sink for streaming LLM tokens or completed responses.
// Supports writing raw text or structured JSONL (including request_ts,
// token_index, is_final metadata) to a file and/or stdout.
class TextStreamSink : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumInputs() > 0) c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  ~TextStreamSink() noexcept(false) override {
    if (out_.is_open()) out_.close();
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    path_ = cc.OptionStr("path", "");
    format_ = cc.OptionStr("format", "jsonl");
    print_stdout_ = cc.OptionBool("print_stdout", false);
    if (format_ != "jsonl" && format_ != "text") {
      return cc.Fail("TextStreamSink: 'format' must be 'jsonl' or 'text'");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    if (!path_.empty()) {
      out_.open(path_, std::ios::out | std::ios::trunc | std::ios::binary);
      if (!out_.is_open()) {
        return cc.Fail(("TextStreamSink: failed to open output file: " + path_).c_str());
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (cc.NumInputs() == 0 || cc.InputIsEmpty(0)) {
      return lmflow::Status::Ok();
    }
    auto pkt = cc.Input(0);
    const char* text_cstr = nullptr;
    if (pkt.IsEmpty() || !pkt.AsStr(&text_cstr) || text_cstr == nullptr) {
      return lmflow::Status::Ok();
    }

    const int64_t ts = cc.InputTimestamp();
    const std::string text(text_cstr);

    bool is_final = false;
    (void)pkt.Metadata("is_final", &is_final);
    int64_t req_ts = ts;
    (void)pkt.Metadata("request_ts", &req_ts);
    int64_t tok_idx = -1;
    (void)pkt.Metadata("token_index", &tok_idx);

    cc.CounterAdd("TextStreamSink.packets", 1);
    if (is_final) {
      cc.CounterAdd("TextStreamSink.responses", 1);
    }

    if (format_ == "jsonl") {
      std::string line = "{\"ts\":" + std::to_string(ts) +
                         ",\"request_ts\":" + std::to_string(req_ts) +
                         ",\"token_index\":" + std::to_string(tok_idx) +
                         ",\"is_final\":" + (is_final ? "true" : "false") +
                         ",\"text\":\"" + json_util::EscapeJson(text) +
                         "\"}\n";
      if (out_.is_open()) {
        out_ << line;
        out_.flush();
      }
      if (print_stdout_) {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
      }
    } else {
      if (out_.is_open()) {
        out_ << text;
        if (is_final) out_ << '\n';
        out_.flush();
      }
      if (print_stdout_) {
        std::fwrite(text.data(), 1, text.size(), stdout);
        if (is_final) std::fputc('\n', stdout);
        std::fflush(stdout);
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& /*cc*/) override {
    if (out_.is_open()) {
      out_.flush();
      out_.close();
    }
    return lmflow::Status::Ok();
  }

 private:
  std::string path_;
  std::string format_ = "jsonl";
  bool print_stdout_ = false;
  std::ofstream out_;
};

}  // namespace lmflow_llama
