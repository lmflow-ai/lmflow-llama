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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <tiny_test_model.gguf>\n", argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];

  TestMissingModelRejected();
  TestPromptTemplateMultimodal();
  TestKernelRunnerTokenStreaming(model_path);
  TestCompleteModeAndReset(model_path);
  TestEndToEndGraphWithStickyInputs(model_path);

  std::printf("ALL lmflow-llama C++ tests PASSED!\n");
  return 0;
}
