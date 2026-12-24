#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "llama_generate.hpp"
#include "lmflow/flow.hpp"
#include "prompt_source.hpp"
#include "prompt_template.hpp"
#include "text_stream_sink.hpp"

namespace lmflow_llama {
LMFLOW_REGISTER_KERNEL(LlamaGenerate);
LMFLOW_REGISTER_KERNEL(PromptTemplate);
LMFLOW_REGISTER_KERNEL(PromptSource);
LMFLOW_REGISTER_KERNEL(TextStreamSink);
}  // namespace lmflow_llama

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__,            \
                   __LINE__, #expr);                                           \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace {

std::string EscapeForJson(const std::string& s) {
  return lmflow_llama::json_util::EscapeJson(s);
}

std::vector<lmflow::Packet> DrainOutputs(lmflow::KernelRunner& runner,
                                         size_t port = 0) {
  std::vector<lmflow::Packet> out;
  while (auto pkt = runner.try_next(port)) {
    out.push_back(std::move(*pkt));
  }
  return out;
}

std::string PacketStr(const lmflow::Packet& pkt) {
  const char* s = nullptr;
  CHECK(pkt.AsStr(&s) && s != nullptr);
  return std::string(s);
}

void TestKernelRunnerTokenStreaming(const std::string& model_path) {
  std::printf("[TEST] KernelRunner token streaming & cooperative continuation\n");
  const std::string opts = "{\"model_path\":\"" + EscapeForJson(model_path) +
                           "\",\"stream_mode\":\"token\",\"max_tokens\":6,"
                           "\"n_ctx\":128,\"n_batch\":64,\"n_threads\":2,"
                           "\"n_gpu_layers\":0,\"temperature\":0.0}";
  lmflow::KernelRunner runner("LlamaGenerate", 1, 1);
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  CHECK(runner.add_input(0, lmflow::Packet::FromStr("hello world").At(100)).ok());
  auto st = runner.process(100);
  if (!st.ok()) {
    const char* err = lmflow_last_error();
    std::fprintf(stderr, "process(100) failed: code=%d msg=%s\n",
                 static_cast<int>(st.code()), err ? err : "<none>");
  }
  CHECK(st.ok());

  std::vector<lmflow::Packet> out = DrainOutputs(runner);

#if LMFLOW_HAS_CONTINUE_STREAMING
  // Cooperative streaming emits 1 token per Process() turn and yields back.
  CHECK(runner.wants_continue());
  int steps = 1;
  while (runner.wants_continue()) {
    CHECK(runner.continue_process().ok());
    auto more = DrainOutputs(runner);
    for (auto& p : more) out.push_back(std::move(p));
    ++steps;
    CHECK(steps <= 16);
  }
  CHECK(steps >= 2);
  std::printf("  cooperative continuation steps: %d, emitted packets: %zu\n",
              steps, out.size());
#else
  std::printf("  inline token stream emitted packets: %zu\n", out.size());
#endif

  CHECK(out.size() >= 2);

  // Verify strictly monotonic timestamps and metadata contract.
  int64_t prev_ts = std::numeric_limits<int64_t>::min();
  std::string combined;
  bool saw_final = false;
  for (size_t i = 0; i < out.size(); ++i) {
    const auto& pkt = out[i];
    CHECK(!pkt.IsEmpty());
    CHECK(pkt.type_id() == LMFLOW_TYPE_STR);
    const int64_t ts = pkt.Timestamp();
    CHECK(ts > prev_ts);
    if (i == 0) CHECK(ts == 100);
    prev_ts = ts;

    int64_t req_ts = -1;
    CHECK(pkt.Metadata("request_ts", &req_ts) && req_ts == 100);
    int64_t tok_idx = -1;
    CHECK(pkt.Metadata("token_index", &tok_idx) && tok_idx >= 0);
    bool is_final = false;
    CHECK(pkt.Metadata("is_final", &is_final));
    if (i + 1 < out.size()) {
      CHECK(!is_final);
    } else {
      CHECK(is_final);
      saw_final = true;
    }
    combined += PacketStr(pkt);
  }
  CHECK(saw_final);
  CHECK(!combined.empty());
  std::printf("  streamed text (%zu bytes): '%s'\n", combined.size(),
              combined.c_str());

  // Second prompt with a smaller timestamp still gets strictly monotonic output timestamps!
  CHECK(runner.add_input(0, lmflow::Packet::FromStr("lmflow edge").At(101)).ok());
  CHECK(runner.process(101).ok());
  auto out2 = DrainOutputs(runner);
#if LMFLOW_HAS_CONTINUE_STREAMING
  while (runner.wants_continue()) {
    CHECK(runner.continue_process().ok());
    auto more = DrainOutputs(runner);
    for (auto& p : more) out2.push_back(std::move(p));
  }
#endif
  CHECK(!out2.empty());
  CHECK(out2.front().Timestamp() > prev_ts);
  int64_t req2_ts = -1;
  CHECK(out2.front().Metadata("request_ts", &req2_ts) && req2_ts == 101);

  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestCompleteModeAndReset(const std::string& model_path) {
  std::printf("[TEST] Complete mode + Graph::reset() warm weight reuse\n");
  const std::string opts = "{\"model_path\":\"" + EscapeForJson(model_path) +
                           "\",\"stream_mode\":\"complete\",\"max_tokens\":5,"
                           "\"n_ctx\":128,\"n_batch\":64,\"n_threads\":2,"
                           "\"n_gpu_layers\":0,\"temperature\":0.0}";
  lmflow::KernelRunner runner("LlamaGenerate", 1, 1);
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());

  std::string first_reply;
  for (int session = 0; session < 2; ++session) {
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr("hello lmflow").At(50)).ok());
    CHECK(runner.process(50).ok());
#if LMFLOW_HAS_CONTINUE_STREAMING
    CHECK(!runner.wants_continue());
#endif
    auto out = DrainOutputs(runner);
    CHECK(out.size() == 1);
    bool is_final = false;
    CHECK(out[0].Metadata("is_final", &is_final) && is_final);
    const std::string reply = PacketStr(out[0]);
    CHECK(!reply.empty());
    if (session == 0) {
      first_reply = reply;
    } else {
      // Deterministic greedy decoding produces identical output after reset.
      CHECK(reply == first_reply);
    }
    CHECK(runner.end_run().ok());
  }
  CHECK(runner.shutdown().ok());
  std::printf("  deterministic reply across 2 sessions: '%s'\n",
              first_reply.c_str());
}

void TestPromptTemplateMultimodal() {
  std::printf("[TEST] PromptTemplate multimodal formatting\n");
  lmflow::KernelRunner runner("PromptTemplate", 2, 1);
  CHECK(runner
            .set_options_json(
                "{\"template\":\"[Scene: {0}] [Speech: {1}] Answer:\",\"default_empty\":\"none\"}")
            .ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  CHECK(runner.add_input(0, lmflow::Packet::FromStr("person 0.92, cup 0.81").At(25)).ok());
  CHECK(runner.add_input(1, lmflow::Packet::FromStr("what is on the desk?").At(25)).ok());
  CHECK(runner.process(25).ok());
  auto out = DrainOutputs(runner);
  CHECK(out.size() == 1);
  CHECK(out[0].Timestamp() == 25);
  CHECK(PacketStr(out[0]) ==
        "[Scene: person 0.92, cup 0.81] [Speech: what is on the desk?] Answer:");
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestEndToEndGraphWithStickyInputs(const std::string& model_path) {
  std::printf("[TEST] End-to-end LMFlow Graph (sticky_inputs + cooperative streaming + reset)\n");
  const std::string out_path = "e2e_stream_out.jsonl";
  const std::string yaml =
      "nodes:\n"
      "  - name: vision_ctx\n"
      "    kernel: PromptSource\n"
      "    output_ports: [scene]\n"
      "    options:\n"
#if LMFLOW_HAS_CONTINUE_STREAMING
      "      prompts: [\"person 94% near laptop\"]\n"
      "      start_ts: 1\n"
      "      step_ts: 10\n"
#else
      "      prompts: [\"person 94% near laptop\", \"person 92% holding cup\"]\n"
      "      start_ts: 100\n"
      "      step_ts: 1000\n"
#endif
      "  - name: speech\n"
      "    kernel: PromptSource\n"
      "    output_ports: [transcript]\n"
      "    options:\n"
      "      prompts: [\"hello world\", \"lmflow ready\"]\n"
      "      start_ts: 100\n"
      "      step_ts: 1000\n"
      "  - name: prompt\n"
      "    kernel: PromptTemplate\n"
      "    input_ports: [scene, transcript]\n"
      "    output_ports: [formatted]\n"
#if LMFLOW_HAS_CONTINUE_STREAMING
      "    sticky_inputs:\n"
      "      - port: scene\n"
      "        require_initial: true\n"
#endif
      "    options:\n"
      "      template: \"Scene: {0} | User: {1} | Assistant:\"\n"
      "  - name: llm\n"
      "    kernel: LlamaGenerate\n"
      "    input_ports: [formatted]\n"
      "    output_ports: [tokens]\n"
      "    options:\n"
      "      model_path: \"" + EscapeForJson(model_path) + "\"\n"
      "      stream_mode: token\n"
      "      max_tokens: 4\n"
      "      n_ctx: 128\n"
      "      n_batch: 64\n"
      "      n_threads: 2\n"
      "      temperature: 0.0\n"
      "  - name: sink\n"
      "    kernel: TextStreamSink\n"
      "    input_ports: [tokens]\n"
      "    options:\n"
      "      path: \"" + out_path + "\"\n"
      "      format: jsonl\n";

  auto graph = lmflow::Graph::from_yaml(yaml.c_str());
  CHECK(graph.valid());

  // Run twice via Graph::reset() to verify warm weight reuse & clean reset.
  for (int run = 0; run < 2; ++run) {
    CHECK(graph.start().ok());
    CHECK(graph.finish().ok());

    std::ifstream ifs(out_path);
    CHECK(ifs.is_open());
    std::string line;
    int total_lines = 0;
    int final_lines = 0;
    while (std::getline(ifs, line)) {
      if (!line.empty()) {
        ++total_lines;
        if (line.find("\"is_final\":true") != std::string::npos) {
          ++final_lines;
        }
      }
    }
    std::printf("  run #%d: emitted %d JSONL token packets across %d completed responses\n",
                run + 1, total_lines, final_lines);
    // 2 speech turns joined with 1 sticky vision context => 2 responses, >=4 tokens each.
    CHECK(final_lines == 2);
    CHECK(total_lines >= 6);

    if (run == 0) {
      CHECK(graph.reset().ok());
    }
  }
}

void TestMissingModelRejected() {
  std::printf("[TEST] Validation rejects missing model_path\n");
  lmflow::KernelRunner runner("LlamaGenerate", 1, 1);
  CHECK(runner.set_options_json("{}").ok());
  CHECK(!runner.initialize().ok());
  CHECK(runner.shutdown().ok());
}

#if LMFLOW_LLAMA_HAS_MTMD
void TestMtmdInputTextPreparation() {
  std::printf("[TEST] mtmd_input_text preparation (text_len + default media marker)\n");
  const std::string marker = mtmd_default_marker();
  CHECK(!marker.empty());

  // 1) Plain prompt without marker gets default marker prepended and non-zero text_len.
  {
    std::string formatted;
    const mtmd_input_text inp =
        lmflow_llama::PrepareMultimodalInputText("describe the desk", &formatted);
    CHECK(formatted == marker + "\ndescribe the desk");
    CHECK(inp.text == formatted.c_str());
    CHECK(inp.text_len == formatted.size());
    CHECK(inp.text_len > 0);
    CHECK(inp.add_special);
    CHECK(inp.parse_special);
    CHECK(std::string(inp.text, inp.text_len).find(marker) != std::string::npos);
  }

  // 2) Prompt already containing the marker preserves it without duplication.
  {
    const std::string raw = "<|im_start|>User:" + marker + "hello<end_of_utterance>";
    std::string formatted;
    const mtmd_input_text inp =
        lmflow_llama::PrepareMultimodalInputText(raw, &formatted);
    CHECK(formatted == raw);
    CHECK(inp.text == formatted.c_str());
    CHECK(inp.text_len == raw.size());
    CHECK(inp.add_special);
    CHECK(inp.parse_special);
  }
}
#endif

#if LMFLOW_LLAMA_HAS_GPU_BUFFER && LMFLOW_LLAMA_HAS_MTMD
struct MockGpuOwner {
  std::vector<unsigned char> bytes;
  int wait_calls = 0;
  int map_calls = 0;
  int unmap_calls = 0;
  bool fail_wait = false;
  std::vector<std::string> trace;
};

int MockWaitFn(void* ctx, uint64_t /*timeout_ns*/) {
  auto* o = static_cast<MockGpuOwner*>(ctx);
  ++o->wait_calls;
  o->trace.push_back("wait");
  return o->fail_wait ? LMFLOW_ERR_KERNEL : LMFLOW_OK;
}

int MockMapFn(void* ctx, void** out_ptr, size_t* out_bytes) {
  auto* o = static_cast<MockGpuOwner*>(ctx);
  ++o->map_calls;
  o->trace.push_back("map");
  *out_ptr = o->bytes.data();
  *out_bytes = o->bytes.size();
  return LMFLOW_OK;
}

void MockUnmapFn(void* ctx, void* /*ptr*/) {
  auto* o = static_cast<MockGpuOwner*>(ctx);
  ++o->unmap_calls;
  o->trace.push_back("unmap");
}

void TestGpuBufferBitmapIngestion(const std::string& model_path) {
  std::printf("[TEST] LMFlowGpuBuffer -> mtmd_bitmap ingestion (RGB8/strided/BGR/RGBA/BGRA/R8/F32/NV12/NV21/I420 + sync/map/bounds)\n");
  lmflow::gpu::RegisterType();

  // 1) Fast zero-copy path: contiguous RGB8 via direct host_ptr.
  {
    std::vector<unsigned char> px = {
        10, 20, 30,  40, 50, 60,
        70, 80, 90, 100, 110, 120,
    };
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
    g.format = LMFLOW_GPU_FORMAT_RGB8;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 2;
    g.height = 2;
    g.channels = 3;
    g.byte_size = px.size();
    g.host_ptr = px.data();

    lmflow_llama::GpuBitmapStats stats{};
    std::string err;
    mtmd_bitmap* bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, &stats, &err);
    CHECK(bmp != nullptr);
    CHECK(err.empty());
    CHECK(stats.direct_host_ptr);
    CHECK(stats.rgb_zero_copy);
    CHECK(mtmd_bitmap_get_nx(bmp) == 2);
    CHECK(mtmd_bitmap_get_ny(bmp) == 2);
    CHECK(mtmd_bitmap_get_n_bytes(bmp) == px.size());
    CHECK(std::memcmp(mtmd_bitmap_get_data(bmp), px.data(), px.size()) == 0);
    mtmd_bitmap_free(bmp);
  }

  // 2) Device-mapped strided RGB8 with sync wait -> map -> unmap ordering.
  {
    MockGpuOwner owner;
    // 2x2 RGB8 with stride=8 (2 bytes row padding per row), offset=4.
    owner.bytes = {
        0xAA, 0xAA, 0xAA, 0xAA,  // offset padding
        1, 2, 3, 4, 5, 6, 0xFF, 0xFF,
        7, 8, 9, 10, 11, 12, 0xEE, 0xEE,
    };
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_VK_BUFFER;
    g.memory_space = LMFLOW_GPU_MEMORY_DEVICE_LOCAL;
    g.format = LMFLOW_GPU_FORMAT_RGB8;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 2;
    g.height = 2;
    g.channels = 3;
    g.byte_size = owner.bytes.size();
    g.plane_count = 1;
    g.planes[0].offset = 4;
    g.planes[0].stride = 8;
    g.host_map = MockMapFn;
    g.host_unmap = MockUnmapFn;
    g.owner_ctx = &owner;
    g.sync.kind = LMFLOW_GPU_SYNC_CALLBACK;
    g.sync.wait_fn = MockWaitFn;
    g.sync.sync_ctx = &owner;

    lmflow_llama::GpuBitmapStats stats{};
    std::string err;
    mtmd_bitmap* bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, &stats, &err);
    CHECK(bmp != nullptr);
    CHECK(!stats.direct_host_ptr);
    CHECK(!stats.rgb_zero_copy);
    CHECK(owner.wait_calls == 1);
    CHECK(owner.map_calls == 1);
    CHECK(owner.unmap_calls == 1);
    CHECK(owner.trace.size() == 3 && owner.trace[0] == "wait" &&
          owner.trace[1] == "map" && owner.trace[2] == "unmap");
    const unsigned char expected[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    CHECK(std::memcmp(mtmd_bitmap_get_data(bmp), expected, sizeof(expected)) == 0);
    mtmd_bitmap_free(bmp);

    // Sync wait failure must abort BEFORE host_map is ever invoked.
    owner.fail_wait = true;
    owner.wait_calls = owner.map_calls = owner.unmap_calls = 0;
    owner.trace.clear();
    CHECK(lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, &stats, &err) == nullptr);
    CHECK(owner.wait_calls == 1);
    CHECK(owner.map_calls == 0);
    CHECK(owner.unmap_calls == 0);
  }

  // 3) BGR8, RGBA8, BGRA8, R8 formats.
  {
    std::vector<unsigned char> bgr = {30, 20, 10};
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.format = LMFLOW_GPU_FORMAT_BGR8;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 1;
    g.height = 1;
    g.byte_size = bgr.size();
    g.host_ptr = bgr.data();
    mtmd_bitmap* bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] == 10 && mtmd_bitmap_get_data(bmp)[1] == 20 &&
          mtmd_bitmap_get_data(bmp)[2] == 30);
    mtmd_bitmap_free(bmp);

    std::vector<unsigned char> bgra = {99, 88, 77, 255};
    g.format = LMFLOW_GPU_FORMAT_BGRA8;
    g.byte_size = bgra.size();
    g.host_ptr = bgra.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] == 77 && mtmd_bitmap_get_data(bmp)[1] == 88 &&
          mtmd_bitmap_get_data(bmp)[2] == 99);
    mtmd_bitmap_free(bmp);

    std::vector<unsigned char> rgba = {12, 34, 56, 200};
    g.format = LMFLOW_GPU_FORMAT_RGBA8;
    g.byte_size = rgba.size();
    g.host_ptr = rgba.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] == 12 && mtmd_bitmap_get_data(bmp)[1] == 34 &&
          mtmd_bitmap_get_data(bmp)[2] == 56);
    mtmd_bitmap_free(bmp);

    std::vector<unsigned char> r8 = {180};
    g.format = LMFLOW_GPU_FORMAT_R8;
    g.byte_size = r8.size();
    g.host_ptr = r8.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] == 180 && mtmd_bitmap_get_data(bmp)[1] == 180 &&
          mtmd_bitmap_get_data(bmp)[2] == 180);
    mtmd_bitmap_free(bmp);
  }

  // 4) NV12, NV21, I420 (2x2 neutral white Y=235, U=128, V=128 -> ~255,255,255).
  {
    // NV12: 2x2 Y plane + 2-byte UV plane.
    std::vector<unsigned char> nv12 = {235, 235, 235, 235, 128, 128};
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.format = LMFLOW_GPU_FORMAT_NV12;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 2;
    g.height = 2;
    g.byte_size = nv12.size();
    g.host_ptr = nv12.data();
    mtmd_bitmap* bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    for (int i = 0; i < 12; ++i) CHECK(mtmd_bitmap_get_data(bmp)[i] >= 253);
    mtmd_bitmap_free(bmp);

    // NV21: reddish tint (Y=81, U=90, V=240 -> high R, low G/B).
    std::vector<unsigned char> nv21 = {81, 81, 81, 81, 240, 90};
    g.format = LMFLOW_GPU_FORMAT_NV21;
    g.byte_size = nv21.size();
    g.host_ptr = nv21.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] > 200);
    CHECK(mtmd_bitmap_get_data(bmp)[1] < 40);
    CHECK(mtmd_bitmap_get_data(bmp)[2] < 40);
    mtmd_bitmap_free(bmp);

    // I420: bluish tint (Y=41, U=240, V=110 -> low R/G, high B).
    std::vector<unsigned char> i420 = {41, 41, 41, 41, 240, 110};
    g.format = LMFLOW_GPU_FORMAT_I420;
    g.byte_size = i420.size();
    g.host_ptr = i420.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, nullptr);
    CHECK(bmp != nullptr);
    CHECK(mtmd_bitmap_get_data(bmp)[0] < 40);
    CHECK(mtmd_bitmap_get_data(bmp)[1] < 40);
    CHECK(mtmd_bitmap_get_data(bmp)[2] > 200);
    mtmd_bitmap_free(bmp);
  }

  // 5) Tensor shapes: NHWC U8 [1,2,2,3] & NCHW F32 [1,3,1,2].
  {
    std::vector<unsigned char> t_u8 = {5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115};
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.format = LMFLOW_GPU_FORMAT_TENSOR;
    g.layout = LMFLOW_GPU_LAYOUT_NHWC;
    g.dtype = LMFLOW_DTYPE_U8;
    g.ndim = 4;
    g.tensor_shape[0] = 1;
    g.tensor_shape[1] = 2;
    g.tensor_shape[2] = 2;
    g.tensor_shape[3] = 3;
    g.byte_size = t_u8.size();
    g.host_ptr = t_u8.data();
    lmflow_llama::GpuBitmapStats stats{};
    mtmd_bitmap* bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, &stats, nullptr);
    CHECK(bmp != nullptr);
    CHECK(stats.rgb_zero_copy);
    CHECK(std::memcmp(mtmd_bitmap_get_data(bmp), t_u8.data(), t_u8.size()) == 0);
    mtmd_bitmap_free(bmp);

    std::vector<float> t_f32 = {1.0f, 0.0f,  0.5f, 0.0f,  0.0f, 1.0f};
    LMFlowGpuBuffer gf{};
    lmflow_gpu_buffer_init(&gf);
    gf.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    gf.format = LMFLOW_GPU_FORMAT_TENSOR;
    gf.layout = LMFLOW_GPU_LAYOUT_NCHW;
    gf.dtype = LMFLOW_DTYPE_F32;
    gf.ndim = 4;
    gf.tensor_shape[0] = 1;
    gf.tensor_shape[1] = 3;
    gf.tensor_shape[2] = 1;
    gf.tensor_shape[3] = 2;
    gf.byte_size = t_f32.size() * sizeof(float);
    gf.host_ptr = t_f32.data();
    bmp = lmflow_llama::CreateMtmdBitmapFromGpuBuffer(gf, nullptr, nullptr);
    CHECK(bmp != nullptr);
    const unsigned char* d = mtmd_bitmap_get_data(bmp);
    CHECK(d[0] == 255 && d[1] == 128 && d[2] == 0);
    CHECK(d[3] == 0 && d[4] == 0 && d[5] == 255);
    mtmd_bitmap_free(bmp);
  }

  // 6) Truncated / out-of-bounds buffer rejected cleanly.
  {
    std::vector<unsigned char> tiny = {1, 2, 3};
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.format = LMFLOW_GPU_FORMAT_RGB8;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 4;
    g.height = 4;
    g.byte_size = tiny.size();
    g.host_ptr = tiny.data();
    std::string err;
    CHECK(lmflow_llama::CreateMtmdBitmapFromGpuBuffer(g, nullptr, &err) == nullptr);
    CHECK(!err.empty());
  }

  // 7) KernelRunner port contract accepts lmflow.gpu.Buffer on optional input[1].
  {
    const std::string opts = "{\"model_path\":\"" + EscapeForJson(model_path) +
                             "\",\"stream_mode\":\"complete\",\"max_tokens\":2,"
                             "\"n_ctx\":128,\"n_batch\":64,\"n_threads\":2,"
                             "\"n_gpu_layers\":0,\"temperature\":0.0}";
    lmflow::KernelRunner runner("LlamaGenerate", 2, 1);
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    std::vector<unsigned char> px(12, 128);
    LMFlowGpuBuffer g{};
    lmflow_gpu_buffer_init(&g);
    g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    g.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
    g.format = LMFLOW_GPU_FORMAT_RGB8;
    g.dtype = LMFLOW_DTYPE_U8;
    g.width = 2;
    g.height = 2;
    g.channels = 3;
    g.byte_size = px.size();
    auto gpu_pkt = lmflow::gpu::MakePacket(
        g, std::move(px),
        [](LMFlowGpuBuffer& desc, std::vector<unsigned char>& storage) {
          desc.host_ptr = storage.data();
          desc.handle.host_buffer.ptr = storage.data();
        }).At(10);

    CHECK(runner.add_input(0, lmflow::Packet::FromStr("describe").At(10)).ok());
    CHECK(runner.add_input(1, std::move(gpu_pkt)).ok());
    // Without mmproj_path, packet passes port-contract validation and reaches
    // the expected mmproj_path error rather than a type mismatch.
    auto st = runner.process(10);
    CHECK(!st.ok());
    const char* msg = lmflow_last_error();
    CHECK(msg != nullptr && std::string(msg).find("mmproj_path") != std::string::npos);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <tiny_test_model.gguf>\n", argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];

  TestMissingModelRejected();
#if LMFLOW_LLAMA_HAS_MTMD
  TestMtmdInputTextPreparation();
#endif
  TestPromptTemplateMultimodal();
  TestKernelRunnerTokenStreaming(model_path);
  TestCompleteModeAndReset(model_path);
  TestEndToEndGraphWithStickyInputs(model_path);
#if LMFLOW_LLAMA_HAS_GPU_BUFFER && LMFLOW_LLAMA_HAS_MTMD
  TestGpuBufferBitmapIngestion(model_path);
#endif

  std::printf("ALL lmflow-llama C++ tests PASSED!\n");
  return 0;
}
