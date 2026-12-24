#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "llama.h"
#include "llama_backend.hpp"
#include "lmflow/flow.hpp"

#if LMFLOW_LLAMA_HAS_MTMD
#include "mtmd-helper.h"
#include "mtmd.h"
#endif

#include "gpu_buffer_bitmap.hpp"

#ifndef LMFLOW_HAS_CONTINUE_STREAMING
#define LMFLOW_HAS_CONTINUE_STREAMING 0
#endif

namespace lmflow_llama {

#if LMFLOW_LLAMA_HAS_MTMD
// Prepares the multimodal prompt (prepending mtmd_default_marker() if absent)
// and returns a fully populated mtmd_input_text referencing formatted_prompt.
// llama.cpp's mtmd_tokenizer slices text by (text, text_len) rather than
// strlen(text), so text_len MUST be set to formatted_prompt->size().
inline mtmd_input_text PrepareMultimodalInputText(
    const std::string& prompt, std::string* formatted_prompt) {
  *formatted_prompt = prompt;
  const char* marker = mtmd_default_marker();
  if (formatted_prompt->find(marker) == std::string::npos) {
    *formatted_prompt = std::string(marker) + "\n" + *formatted_prompt;
  }
  mtmd_input_text inp{};
  inp.text = formatted_prompt->c_str();
  inp.text_len = formatted_prompt->size();
  inp.add_special = true;
  inp.parse_special = true;
  return inp;
}
#endif

struct LlamaConfig {
  std::string model_path;
  std::string mmproj_path;
  std::string stream_mode = "token";  // "token" | "complete"
  int32_t n_ctx = 2048;
  int32_t n_batch = 512;
  int32_t n_threads = 4;
  int32_t n_gpu_layers = 0;  // 0 = CPU, -1 / 999 = offload all layers
  int32_t max_tokens = 128;
  float temperature = 0.0f;  // 0.0 = greedy deterministic
  float top_p = 0.95f;
  int32_t top_k = 40;
  uint32_t seed = 42;
  bool use_mmap = true;
  bool mmproj_use_gpu = true;
  std::vector<std::string> stop_sequences;
};

struct ActiveGeneration {
  bool active = false;
  int64_t request_ts = 0;
  int32_t generated_tokens = 0;
  int32_t n_past = 0;
  std::string full_text;
  std::string pending_utf8;
  std::chrono::steady_clock::time_point start_time{};
  bool first_token_recorded = false;
};

inline size_t CompleteUtf8PrefixLen(const std::string& s) {
  const size_t n = s.size();
  if (n == 0) return 0;
  size_t i = n;
  while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
    --i;
  }
  if (i == 0) return n;
  const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
  size_t expected = 1;
  if ((lead & 0x80) == 0x00) {
    expected = 1;
  } else if ((lead & 0xE0) == 0xC0) {
    expected = 2;
  } else if ((lead & 0xF0) == 0xE0) {
    expected = 3;
  } else if ((lead & 0xF8) == 0xF0) {
    expected = 4;
  } else {
    return n;
  }
  const size_t avail = n - (i - 1);
  return (avail >= expected) ? n : (i - 1);
}

inline std::string TokenToPiece(const llama_vocab* vocab, llama_token tok) {
  char buf[256];
  int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)),
                                   0, /*special=*/false);
  if (n < 0) {
    std::string big(static_cast<size_t>(-n), '\0');
    int32_t n2 = llama_token_to_piece(vocab, tok, big.data(),
                                      static_cast<int32_t>(big.size()), 0, false);
    if (n2 < 0) return "";
    big.resize(static_cast<size_t>(n2));
    return big;
  }
  return std::string(buf, static_cast<size_t>(n));
}

// Local GGUF LLM & Multimodal VLM inference kernel powered by llama.cpp.
//
// - Keeps llama_model (and optional mtmd_context) loaded across Graph::reset()
//   for zero-reload session restarts.
// - Supports cooperative per-token streaming via LMFlow v0.8.0's
//   cc.ContinueStreaming() (additive Core ABI v6), emitting one token packet
//   per Process() turn so downstream sinks see minimum TTFT.
// - Enforces strictly monotonic output timestamps across multi-token streams:
//   ts = max(request_ts, last_emitted_ts + 1).
// - Attaches request_ts (int64), token_index (int64), and is_final (bool)
//   packet metadata on every emitted Str packet.
class LlamaGenerate : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
#if LMFLOW_LLAMA_HAS_GPU_BUFFER
    (void)lmflow::gpu::RegisterType();
#endif
    if (c.NumInputs() > 0) c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
    if (c.NumInputs() > 1) c.InputSetAny(1);
    if (c.NumOutputs() > 0) c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  LlamaGenerate() = default;
  ~LlamaGenerate() noexcept(false) override { FreeAll(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
#if LMFLOW_LLAMA_HAS_GPU_BUFFER
    (void)lmflow::gpu::RegisterType();
#endif
    EnsureLlamaBackendInit();

    const char* model_cstr = nullptr;
    if (cc.RequireOption("model_path", &model_cstr) != LMFLOW_OK ||
        model_cstr == nullptr || model_cstr[0] == '\0') {
      return cc.Fail("LlamaGenerate: required option 'model_path' is missing or empty");
    }
    cfg_.model_path = model_cstr;
    cfg_.mmproj_path = cc.OptionStr("mmproj_path", "");
    cfg_.stream_mode = cc.OptionStr("stream_mode", "token");
    cfg_.n_ctx = static_cast<int32_t>(cc.OptionI64("n_ctx", 2048));
    cfg_.n_batch = static_cast<int32_t>(cc.OptionI64("n_batch", 512));
    cfg_.n_threads = static_cast<int32_t>(cc.OptionI64("n_threads", 4));
    cfg_.n_gpu_layers = static_cast<int32_t>(cc.OptionI64("n_gpu_layers", 0));
    cfg_.max_tokens = static_cast<int32_t>(cc.OptionI64("max_tokens", 128));
    cfg_.temperature = static_cast<float>(cc.OptionF64("temperature", 0.0));
    cfg_.top_p = static_cast<float>(cc.OptionF64("top_p", 0.95));
    cfg_.top_k = static_cast<int32_t>(cc.OptionI64("top_k", 40));
    cfg_.seed = static_cast<uint32_t>(cc.OptionI64("seed", 42));
    cfg_.use_mmap = cc.OptionBool("use_mmap", true);
    cfg_.mmproj_use_gpu = cc.OptionBool("mmproj_use_gpu", true);

    cfg_.stop_sequences.clear();
    const size_t n_stops = cc.OptionCount("stop_sequences");
    if (n_stops > 0) {
      std::vector<const char*> ptrs(n_stops, nullptr);
      const size_t got = cc.OptionArray("stop_sequences", ptrs.data(), ptrs.size());
      const size_t cnt = got < ptrs.size() ? got : ptrs.size();
      for (size_t i = 0; i < cnt; ++i) {
        if (ptrs[i] != nullptr && ptrs[i][0] != '\0') {
          cfg_.stop_sequences.emplace_back(ptrs[i]);
        }
      }
    }

    if (cfg_.stream_mode != "token" && cfg_.stream_mode != "complete") {
      return cc.Fail("LlamaGenerate: 'stream_mode' must be 'token' or 'complete'");
    }
    if (cfg_.n_ctx <= 0) {
      return cc.Fail("LlamaGenerate: 'n_ctx' must be > 0");
    }
    if (cfg_.n_batch <= 0) {
      return cc.Fail("LlamaGenerate: 'n_batch' must be > 0");
    }
    if (cfg_.n_threads <= 0) cfg_.n_threads = 1;
    if (cfg_.max_tokens < 0) {
      return cc.Fail("LlamaGenerate: 'max_tokens' must be >= 0");
    }

    // Load GGUF model weights once in Initialize() so Graph::reset() reuses them.
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg_.n_gpu_layers;
    mparams.load_mode = cfg_.use_mmap ? LLAMA_LOAD_MODE_AUTO : LLAMA_LOAD_MODE_NONE;

    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (model_ == nullptr) {
      return cc.Fail(
          ("LlamaGenerate: failed to load GGUF model: " + cfg_.model_path).c_str());
    }
    vocab_ = llama_model_get_vocab(model_);
    if (vocab_ == nullptr) {
      FreeAll();
      return cc.Fail("LlamaGenerate: model vocabulary is null");
    }

    if (!cfg_.mmproj_path.empty()) {
#if LMFLOW_LLAMA_HAS_MTMD
      mtmd_context_params mtmd_params = mtmd_context_params_default();
      mtmd_params.use_gpu = cfg_.mmproj_use_gpu && (cfg_.n_gpu_layers != 0);
      mtmd_params.n_threads = cfg_.n_threads;
      mtmd_params.print_timings = false;
      mtmd_ctx_ = mtmd_init_from_file(cfg_.mmproj_path.c_str(), model_, mtmd_params);
      if (mtmd_ctx_ == nullptr) {
        FreeAll();
        return cc.Fail(
            ("LlamaGenerate: failed to load mmproj projector: " + cfg_.mmproj_path)
                .c_str());
      }
#else
      FreeAll();
      return cc.Fail(
          "LlamaGenerate: mmproj_path configured, but plugin built without mtmd support");
#endif
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(cfg_.n_ctx);
    cparams.n_batch = static_cast<uint32_t>(std::min(cfg_.n_batch, cfg_.n_ctx));
    cparams.n_ubatch = cparams.n_batch;
    cparams.n_threads = cfg_.n_threads;
    cparams.n_threads_batch = cfg_.n_threads;
    cparams.no_perf = true;

    lctx_ = llama_init_from_model(model_, cparams);
    if (lctx_ == nullptr) {
      FreeAll();
      return cc.Fail("LlamaGenerate: failed to create llama_context");
    }

    batch_ = llama_batch_ext_init(lctx_);
    if (batch_ == nullptr) {
      FreeAll();
      return cc.Fail("LlamaGenerate: failed to allocate llama_batch_ext");
    }

    sampler_ = BuildSampler();
    if (sampler_ == nullptr) {
      FreeAll();
      return cc.Fail("LlamaGenerate: failed to create llama_sampler chain");
    }

    model_loads_.fetch_add(1, std::memory_order_relaxed);
    cc.CounterAdd("LlamaGenerate.model_loads", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    // Reset per-run state and KV cache while keeping model_ & mtmd_ctx_ warm.
    gen_ = ActiveGeneration{};
    has_emitted_ = false;
    last_emitted_ts_ = std::numeric_limits<int64_t>::min();
    if (lctx_ != nullptr) {
      llama_memory_clear(llama_get_memory(lctx_), /*data=*/true);
    }
    if (sampler_ != nullptr) {
      llama_sampler_reset(sampler_);
    }
    cc.CounterAdd("LlamaGenerate.sessions", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    // Continuation turn: step one token for the active streaming generation.
    if (gen_.active) {
      return StepActiveGeneration(cc);
    }

    // Fresh prompt turn: read input 0 (Str prompt) and optional input 1 (Bytes/Buffer image).
    if (cc.NumInputs() == 0 || cc.InputIsEmpty(0)) {
      return lmflow::Status::Ok();
    }
    auto prompt_pkt = cc.Input(0);
    const char* prompt_cstr = nullptr;
    if (prompt_pkt.IsEmpty() || !prompt_pkt.AsStr(&prompt_cstr) ||
        prompt_cstr == nullptr) {
      return cc.Fail("LlamaGenerate: input[0] must be a valid Str packet");
    }

    const int64_t req_ts = cc.InputTimestamp();
    const std::string prompt(prompt_cstr);

    // Optional multimodal attachment on input port 1 (encoded JPEG/PNG Bytes or raw RGB Buffer).
    lmflow::Packet media_pkt;
    bool has_media = false;
    if (cc.NumInputs() > 1 && !cc.InputIsEmpty(1)) {
      media_pkt = cc.Input(1);
      has_media = !media_pkt.IsEmpty();
    }

    auto st = StartGeneration(cc, req_ts, prompt, has_media ? &media_pkt : nullptr);
    if (!st.ok()) return st;

    if (cfg_.max_tokens == 0) {
      gen_.active = false;
      return EmitPacket(cc, "", req_ts, 0, /*is_final=*/true, "length");
    }

    if (cfg_.stream_mode == "token") {
#if LMFLOW_HAS_CONTINUE_STREAMING
      // Emit one token now and cooperatively yield back to the LMFlow scheduler.
      return StepActiveGeneration(cc);
#else
      // Fallback when built against pre-v0.8.0 SDK headers: emit token loop inline.
      while (gen_.active) {
        auto step_st = StepActiveGeneration(cc);
        if (!step_st.ok()) return step_st;
      }
      return lmflow::Status::Ok();
#endif
    }

    // Complete mode: decode until EOS / stop / max_tokens and emit one packet.
    while (gen_.active) {
      auto step_st = StepActiveGeneration(cc);
      if (!step_st.ok()) return step_st;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& /*cc*/) override {
    gen_.active = false;
    if (lctx_ != nullptr) {
      llama_memory_clear(llama_get_memory(lctx_), /*data=*/true);
    }
    return lmflow::Status::Ok();
  }

 private:
  llama_sampler* BuildSampler() const {
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler* chain = llama_sampler_chain_init(sparams);
    if (chain == nullptr) return nullptr;
    if (cfg_.temperature <= 0.0f) {
      llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
      if (cfg_.top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(cfg_.top_k));
      }
      if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(cfg_.top_p, 1));
      }
      llama_sampler_chain_add(chain, llama_sampler_init_temp(cfg_.temperature));
      llama_sampler_chain_add(chain, llama_sampler_init_dist(cfg_.seed));
    }
    return chain;
  }

  int64_t NextMonotonicTs(int64_t request_ts) {
    int64_t ts = request_ts;
    if (has_emitted_ && ts <= last_emitted_ts_) {
      ts = last_emitted_ts_ + 1;
    }
    has_emitted_ = true;
    last_emitted_ts_ = ts;
    return ts;
  }

  lmflow::Status EmitPacket(lmflow::Context& cc, const std::string& text,
                            int64_t request_ts, int32_t token_index,
                            bool is_final, const char* finish_reason) {
    const int64_t out_ts = NextMonotonicTs(request_ts);
    auto pkt = lmflow::Packet::FromStr(text.c_str()).At(out_ts);
    pkt.SetMetadata("request_ts", request_ts);
    pkt.SetMetadata("token_index", static_cast<int64_t>(token_index));
    pkt.SetMetadata("is_final", is_final);
    if (is_final && finish_reason != nullptr && finish_reason[0] != '\0') {
      pkt.SetMetadata("finish_reason", finish_reason);
    }
    if (is_final) {
      cc.CounterAdd("LlamaGenerate.requests_completed", 1);
    }
    cc.Emit(0, std::move(pkt));
    return lmflow::Status::Ok();
  }

  lmflow::Status StartGeneration(lmflow::Context& cc, int64_t request_ts,
                                 const std::string& prompt,
                                 const lmflow::Packet* media_pkt) {
    llama_memory_clear(llama_get_memory(lctx_), /*data=*/true);
    llama_sampler_reset(sampler_);

    gen_ = ActiveGeneration{};
    gen_.active = true;
    gen_.request_ts = request_ts;
    gen_.start_time = std::chrono::steady_clock::now();

    cc.CounterAdd("LlamaGenerate.requests_started", 1);

    if (media_pkt != nullptr) {
#if LMFLOW_LLAMA_HAS_MTMD
      if (mtmd_ctx_ == nullptr) {
        gen_.active = false;
        return cc.Fail(
            "LlamaGenerate: received media packet on input[1], but 'mmproj_path' is not configured");
      }
      return PrefillMultimodal(cc, prompt, *media_pkt);
#else
      gen_.active = false;
      return cc.Fail(
          "LlamaGenerate: received media packet on input[1], but mtmd support is disabled");
#endif
    }

    return PrefillText(cc, prompt);
  }

  lmflow::Status PrefillText(lmflow::Context& cc, const std::string& prompt) {
    const int32_t max_prompt_tokens = std::max(1, cfg_.n_ctx - 1);
    std::vector<llama_token> tokens(static_cast<size_t>(prompt.size()) + 16);
    int32_t n_tok = llama_tokenize(
        vocab_, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()),
        /*add_special=*/true, /*parse_special=*/true);
    if (n_tok < 0) {
      tokens.resize(static_cast<size_t>(-n_tok));
      n_tok = llama_tokenize(
          vocab_, prompt.c_str(), static_cast<int32_t>(prompt.size()),
          tokens.data(), static_cast<int32_t>(tokens.size()),
          /*add_special=*/true, /*parse_special=*/true);
    }
    if (n_tok <= 0) {
      tokens.clear();
      tokens.push_back(llama_vocab_bos(vocab_));
      n_tok = 1;
    } else if (n_tok > max_prompt_tokens) {
      tokens.resize(static_cast<size_t>(max_prompt_tokens));
      n_tok = max_prompt_tokens;
    } else {
      tokens.resize(static_cast<size_t>(n_tok));
    }

    const int32_t chunk_cap = std::min(cfg_.n_batch, cfg_.n_ctx);
    int32_t offset = 0;
    while (offset < n_tok) {
      const int32_t n_cur = std::min(chunk_cap, n_tok - offset);
      llama_batch_ext_clear(batch_);
      for (int32_t i = 0; i < n_cur; ++i) {
        const llama_pos pos = static_cast<llama_pos>(offset + i);
        const bool want_logits = (offset + i == n_tok - 1);
        const int32_t idx = llama_batch_ext_add_token(
            batch_, /*seq_id=*/0, tokens[static_cast<size_t>(offset + i)]);
        if (idx < 0) {
          return cc.Fail(("LlamaGenerate: llama_batch_ext_add_token failed (" +
                          std::to_string(idx) + ")").c_str());
        }
        llama_batch_ext_set_pos(batch_, idx, &pos);
        llama_batch_ext_set_output_logits(batch_, idx, want_logits);
      }
      const int32_t rc = llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
      if (rc != 0) {
        gen_.active = false;
        return cc.Fail(
            ("LlamaGenerate: llama_process prefill failed with code " +
             std::to_string(rc))
                .c_str());
      }
      offset += n_cur;
    }

    gen_.n_past = n_tok;
    cc.CounterAdd("LlamaGenerate.prompt_tokens", static_cast<int64_t>(n_tok));
    return lmflow::Status::Ok();
  }

#if LMFLOW_LLAMA_HAS_MTMD
  lmflow::Status PrefillMultimodal(lmflow::Context& cc,
                                   const std::string& prompt,
                                   const lmflow::Packet& media_pkt) {
    mtmd_bitmap* bmp = nullptr;
    const uint64_t tid = media_pkt.type_id();
    if (tid == LMFLOW_TYPE_BYTES) {
      const void* data = nullptr;
      size_t len = 0;
      if (!media_pkt.AsBytes(&data, &len) || data == nullptr || len == 0) {
        gen_.active = false;
        return cc.Fail("LlamaGenerate: invalid Bytes packet on input[1]");
      }
      const mtmd_helper_bitmap_wrapper wrapped = mtmd_helper_bitmap_init_from_buf(
          mtmd_ctx_, static_cast<const unsigned char*>(data), len,
          /*placeholder=*/false, mtmd_helper_init_opt_default());
      bmp = wrapped.bitmap;
    } else if (tid == LMFLOW_TYPE_BUFFER) {
      LMFlowBuffer bv{};
      if (!media_pkt.AsBuffer(&bv) || bv.ndim != 3 || bv.shape[2] != 3 ||
          bv.dtype != LMFLOW_DTYPE_U8 || bv.data == nullptr) {
        gen_.active = false;
        return cc.Fail(
            "LlamaGenerate: Buffer on input[1] must have shape [H, W, 3] and dtype U8 (RGB)");
      }
      const uint32_t ny = static_cast<uint32_t>(bv.shape[0]);
      const uint32_t nx = static_cast<uint32_t>(bv.shape[1]);
      bmp = mtmd_bitmap_init(nx, ny, static_cast<const unsigned char*>(bv.data));
#if LMFLOW_LLAMA_HAS_GPU_BUFFER
    } else if (tid == lmflow::gpu::TypeId()) {
      const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(media_pkt);
      if (gpu == nullptr) {
        gen_.active = false;
        return cc.Fail("LlamaGenerate: invalid lmflow.gpu.Buffer packet on input[1]");
      }
      GpuBitmapStats gpu_stats{};
      std::string gpu_err;
      bmp = CreateMtmdBitmapFromGpuBuffer(*gpu, &gpu_stats, &gpu_err);
      if (bmp == nullptr) {
        gen_.active = false;
        return cc.Fail(
            ("LlamaGenerate: failed to ingest lmflow.gpu.Buffer: " + gpu_err)
                .c_str());
      }
      cc.CounterAdd("LlamaGenerate.gpu_buffer_inputs", 1);
      if (gpu_stats.direct_host_ptr) {
        cc.CounterAdd("LlamaGenerate.gpu_buffer_direct_host_ptr", 1);
      } else {
        cc.CounterAdd("LlamaGenerate.gpu_buffer_host_mapped", 1);
      }
      if (gpu_stats.rgb_zero_copy) {
        cc.CounterAdd("LlamaGenerate.gpu_buffer_rgb_zero_copy", 1);
      }
#endif
    } else {
      gen_.active = false;
      return cc.Fail(
          "LlamaGenerate: input[1] media packet must be Bytes (JPEG/PNG/WAV), "
          "U8 [H,W,3] Buffer, or lmflow.gpu.Buffer");
    }

    if (bmp == nullptr) {
      gen_.active = false;
      return cc.Fail("LlamaGenerate: failed to decode multimodal bitmap");
    }

    std::string mm_prompt;
    const mtmd_input_text inp = PrepareMultimodalInputText(prompt, &mm_prompt);

    mtmd_input_chunks* chunks = mtmd_input_chunks_init();

    const mtmd_bitmap* bitmaps[1] = {bmp};
    const int32_t tok_rc = mtmd_tokenize(mtmd_ctx_, chunks, &inp, bitmaps, 1);
    if (tok_rc != 0) {
      mtmd_input_chunks_free(chunks);
      mtmd_bitmap_free(bmp);
      gen_.active = false;
      return cc.Fail(
          ("LlamaGenerate: mtmd_tokenize failed with code " +
           std::to_string(tok_rc))
              .c_str());
    }

    llama_pos new_n_past = 0;
    const int32_t eval_rc = mtmd_helper_eval_chunks(
        mtmd_ctx_, lctx_, chunks, /*n_past=*/0, /*seq_id=*/0,
        std::min(cfg_.n_batch, cfg_.n_ctx), /*logits_last=*/true, &new_n_past);

    const size_t n_tokens = mtmd_helper_get_n_tokens(chunks);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);

    if (eval_rc != 0) {
      gen_.active = false;
      return cc.Fail(
          ("LlamaGenerate: mtmd_helper_eval_chunks failed with code " +
           std::to_string(eval_rc))
              .c_str());
    }

    gen_.n_past = static_cast<int32_t>(new_n_past);
    cc.CounterAdd("LlamaGenerate.prompt_tokens", static_cast<int64_t>(n_tokens));
    cc.CounterAdd("LlamaGenerate.multimodal_requests", 1);
    return lmflow::Status::Ok();
  }
#endif

  bool MatchesStopSequence(std::string& text) const {
    for (const auto& stop : cfg_.stop_sequences) {
      if (stop.empty()) continue;
      if (text.size() >= stop.size() &&
          text.compare(text.size() - stop.size(), stop.size(), stop) == 0) {
        text.resize(text.size() - stop.size());
        return true;
      }
    }
    return false;
  }

  lmflow::Status StepActiveGeneration(lmflow::Context& cc) {
    const llama_token tok = llama_sampler_sample(sampler_, lctx_, /*idx=*/-1);
    llama_sampler_accept(sampler_, tok);

    if (!gen_.first_token_recorded) {
      gen_.first_token_recorded = true;
      const auto ttft_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - gen_.start_time)
              .count();
      cc.CounterAdd("LlamaGenerate.ttft_us_total",
                    static_cast<int64_t>(ttft_us));
    }

    const bool is_eog = llama_vocab_is_eog(vocab_, tok);
    std::string piece;
    if (!is_eog) {
      piece = TokenToPiece(vocab_, tok);
      gen_.full_text += piece;
      gen_.pending_utf8 += piece;
      ++gen_.generated_tokens;
      cc.CounterAdd("LlamaGenerate.tokens_generated", 1);
    }

    const bool hit_stop = !is_eog && MatchesStopSequence(gen_.full_text);
    const bool hit_len = gen_.generated_tokens >= cfg_.max_tokens;
    const bool hit_ctx = (gen_.n_past + 1) >= cfg_.n_ctx;
    const bool finished = is_eog || hit_stop || hit_len || hit_ctx;

    const char* reason = is_eog ? "stop" : (hit_stop ? "stop_sequence" : "length");

    if (finished) {
      gen_.active = false;
      if (cfg_.stream_mode == "complete") {
        return EmitPacket(cc, gen_.full_text, gen_.request_ts,
                          gen_.generated_tokens, /*is_final=*/true, reason);
      }
      std::string final_chunk = std::move(gen_.pending_utf8);
      gen_.pending_utf8.clear();
      return EmitPacket(cc, final_chunk, gen_.request_ts,
                        gen_.generated_tokens > 0 ? gen_.generated_tokens - 1 : 0,
                        /*is_final=*/true, reason);
    }

    // Feed sampled token back into KV cache for next step.
    llama_batch_ext_clear(batch_);
    const int32_t idx = llama_batch_ext_add_token(batch_, /*seq_id=*/0, tok);
    if (idx < 0) {
      return cc.Fail(("LlamaGenerate: decode llama_batch_ext_add_token failed (" +
                      std::to_string(idx) + ")").c_str());
    }
    const llama_pos next_pos = static_cast<llama_pos>(gen_.n_past);
    llama_batch_ext_set_pos(batch_, idx, &next_pos);
    llama_batch_ext_set_output_logits(batch_, idx, true);
    const int32_t rc = llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
    if (rc != 0) {
      gen_.active = false;
      return cc.Fail(
          ("LlamaGenerate: llama_process decode step failed with code " +
           std::to_string(rc))
              .c_str());
    }
    ++gen_.n_past;

    if (cfg_.stream_mode == "token") {
      const size_t safe_len = CompleteUtf8PrefixLen(gen_.pending_utf8);
      if (safe_len > 0) {
        std::string chunk = gen_.pending_utf8.substr(0, safe_len);
        gen_.pending_utf8.erase(0, safe_len);
        auto emit_st = EmitPacket(cc, chunk, gen_.request_ts,
                                  gen_.generated_tokens - 1,
                                  /*is_final=*/false, nullptr);
        if (!emit_st.ok()) {
          gen_.active = false;
          return emit_st;
        }
      }
#if LMFLOW_HAS_CONTINUE_STREAMING
      // Yield back to LMFlow scheduler so downstream nodes consume this token
      // immediately before we decode the next token.
      cc.ContinueStreaming();
#endif
    }

    return lmflow::Status::Ok();
  }

  void FreeAll() {
    if (sampler_ != nullptr) {
      llama_sampler_free(sampler_);
      sampler_ = nullptr;
    }
    if (batch_ != nullptr) {
      llama_batch_ext_free(batch_);
      batch_ = nullptr;
    }
    if (lctx_ != nullptr) {
      llama_free(lctx_);
      lctx_ = nullptr;
    }
#if LMFLOW_LLAMA_HAS_MTMD
    if (mtmd_ctx_ != nullptr) {
      mtmd_free(mtmd_ctx_);
      mtmd_ctx_ = nullptr;
    }
#endif
    if (model_ != nullptr) {
      llama_model_free(model_);
      model_ = nullptr;
    }
    vocab_ = nullptr;
  }

  LlamaConfig cfg_;
  llama_model* model_ = nullptr;
  const llama_vocab* vocab_ = nullptr;
  llama_context* lctx_ = nullptr;
  llama_batch_ext* batch_ = nullptr;
  llama_sampler* sampler_ = nullptr;
#if LMFLOW_LLAMA_HAS_MTMD
  mtmd_context* mtmd_ctx_ = nullptr;
#endif
  ActiveGeneration gen_;
  bool has_emitted_ = false;
  int64_t last_emitted_ts_ = std::numeric_limits<int64_t>::min();
  std::atomic<uint64_t> model_loads_{0};
};

}  // namespace lmflow_llama
