# lmflow-llama

[![Release](https://img.shields.io/github/v/release/lmflow-ai/lmflow-llama?style=flat-square&color=14b8a6)](https://github.com/lmflow-ai/lmflow-llama/releases)
[![CI](https://github.com/lmflow-ai/lmflow-llama/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow-llama/actions/workflows/ci.yml)
[![ABI](https://img.shields.io/badge/ABI-Core%20v6%20%C2%B7%20Plugin%20v3-0f172a?style=flat-square)](https://github.com/lmflow-ai/lmflow/blob/main/docs/kernel-plugins.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

Out-of-tree **LLM & Vision-Language Model (VLM)** inference plugin for [LMFlow](https://github.com/lmflow-ai/lmflow), powered by [llama.cpp](https://github.com/ggml-org/llama.cpp) (`b13602`) + `libmtmd` (multimodal vision projector).

Shipped as a **Plugin ABI v3 / Core ABI v6** relocatable bundle (`liblmflow_llama.so` / `liblmflow_llama.dylib` / `lmflow_llama.dll`) with **sealed symbol exports** (exports only the 3 `lmflow_kernel_plugin_*` entry points — zero `ggml_*` symbol collisions when loaded alongside `lmflow-whisper` or other GGML plugins) plus a static library (`liblmflow_llama_static.a`) for Android arm64 / iOS embedding.

## Features

- **Text LLM & VLM in one kernel (`LlamaGenerate`)**: loads any GGUF text model, plus an optional `mmproj_path` (`libmtmd`) to accept an `lmflow.gpu.Buffer` (zero-copy `RGB8` fast path plus `BGR8`/`RGBA8`/`BGRA8`/`R8`/`RGB_F32`/`NV12`/`NV21`/`I420` from `VideoDecodeHw`, Vulkan/OpenCL bridges, or Android CameraX `AHardwareBuffer`), RGB `Buffer ([H,W,3] U8)`, or encoded JPEG/PNG `Bytes` packet on optional `input_ports[1]`.
- **Cooperative token streaming (LMFlow v0.8.0+)**: calls `ctx.ContinueStreaming()` (`lmflow_ctx_request_continue`) so `Process()` yields one UTF-8-safe token chunk per turn for low TTFT and immediate downstream delivery (gracefully falls back to inline emission on LMFlow v0.7.x).
- **Warm weight reuse across `Graph::reset()`**: loads GGUF + `mmproj` weights once in `Initialize()` and resets only KV cache / sampler / streaming cursor in `BeginRun()`.
- **Structured token metadata**: monotonic timestamps (`max(prompt_ts, last_emitted_ts + 1)`) plus `request_ts`, `token_index`, `is_final`, and `finish_reason` metadata on every emitted packet.
- **Single-YAML See + Hear + Think**: fuse `lmflow-ncnn` (vision) + `lmflow-whisper` (speech) + `lmflow-llama` (streaming LLM) in one YAML using LMFlow v0.8.0 `sticky_inputs` with zero glue code.

## Kernels

| Kernel | Inputs | Outputs | Role |
| --- | --- | --- | --- |
| `LlamaGenerate` | `[Str prompt, optional lmflow.gpu.Buffer/Buffer/Bytes image]` | `[Str token_or_reply]` | GGUF LLM / mtmd VLM inference (`stream_mode: token \| complete`) |
| `PromptTemplate` | `[Any...]` (1..N ports) | `[Str prompt]` | Formats `{0}`, `{1}`, ... placeholders (pairs cleanly with `sticky_inputs`) |
| `PromptSource` | `[]` | `[Str prompt]` | Deterministic prompt source for CLI demos, benchmarks, and tests |
| `TextStreamSink` | `[Str token]` | `[]` | Writes streamed `text` or `jsonl` output with token metadata |

### `LlamaGenerate` Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `model_path` | `string` | *(required)* | Path to GGUF LLM weights |
| `mmproj_path` | `string` | `""` | Optional `libmtmd` multimodal vision projector GGUF path (enables image input on port `1`) |
| `stream_mode` | `string` | `"token"` | `"token"` (cooperative token-by-token streaming via `ContinueStreaming()`) or `"complete"` |
| `n_ctx` | `int` | `2048` | Context window size in tokens |
| `n_batch` | `int` | `512` | Prompt evaluation batch size |
| `n_threads` | `int` | `4` | CPU threads for prompt & token decode |
| `n_gpu_layers` | `int` | `0` | Number of transformer layers offloaded to GPU (Metal / Vulkan / CUDA) |
| `max_tokens` | `int` | `128` | Maximum generated tokens per prompt |
| `temperature` / `top_p` / `top_k` | `f64` / `f64` / `int` | `0.0` / `0.95` / `40` | Sampling parameters (`temperature: 0.0` selects greedy decoding) |
| `seed` | `int` | `42` | RNG seed for deterministic sampling |
| `stop_sequences` | `string[]` | `[]` | Optional stop strings halting generation early |
| `use_mmap` / `mmproj_use_gpu` | `bool` | `true` / `true` | Memory-map GGUF weights / offload `mmproj` vision encoder to GPU |

Supporting kernel options:
- `PromptTemplate`: `template` (default `"{0}"`), `default_empty` (`""`), `system_prompt` (`""`).
- `PromptSource`: `prompts` (string array) or `prompt` (single string), `start_ts` (`0`), `step_ts` (`1000`).
- `TextStreamSink`: `path` (`""`), `format` (`"jsonl"` or `"text"`), `print_stdout` (`false`).

## Prebuilt Releases & Quick Start

Prebuilt SHA-256 verified bundles are published on [GitHub Releases](https://github.com/lmflow-ai/lmflow-llama/releases) for **4 desktop/edge targets + Android `arm64-v8a`**:

| Target | Artifact | Format |
| --- | --- | --- |
| `linux-x86_64` | `lmflow-llama-<tag>-linux-x86_64.tar.gz` | Shared plugin (`liblmflow_llama.so`) |
| `linux-aarch64` | `lmflow-llama-<tag>-linux-aarch64.tar.gz` | Shared plugin (`liblmflow_llama.so`) |
| `macos-arm64` | `lmflow-llama-<tag>-macos-arm64.tar.gz` | Shared plugin (`liblmflow_llama.dylib`, Metal enabled) |
| `windows-x86_64` | `lmflow-llama-<tag>-windows-x86_64.zip` | Shared plugin (`lmflow_llama.dll`) |
| `android-arm64` | `lmflow-llama-<tag>-android-arm64.tar.gz` | Static library (`liblmflow_llama_static.a`) |

### Option 1 — Install prebuilt plugin (LMFlow v0.8.0+)

```bash
lmflow plugin install lmflow-llama
lmflow kernels --contracts | grep LlamaGenerate
```

### Option 2 — Build from source against a prebuilt LMFlow SDK

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Optional GPU backends: `-DLMFLOW_LLAMA_ENABLE_VULKAN=ON` (Linux/Android) or `-DLMFLOW_LLAMA_ENABLE_CUDA=ON`. On macOS arm64, Metal (`GGML_METAL=ON`, embedded metallib) is enabled automatically.

## Flagship Demo: Single-YAML "See + Hear + Think" Assistant

`pipelines/see_hear_think.yaml` composes three independent plugins in one declarative DAG with zero glue code:

```text
[SEE: lmflow-ncnn]    camera_sim -> NcnnInfer -> TopKClassify ──(sticky: scene)──┐
                                                                                 ▼
[HEAR: lmflow-whisper] mic_wav -> AudioVadGate -> WhisperTranscribe ──────▶ PromptTemplate -> LlamaGenerate -> TextStreamSink
                                                                           [THINK: lmflow-llama cooperative token streaming]
```

Run with the LMFlow v0.8.0 live browser DAG inspector (`--ui`) and offline Chrome trace / DOT diagnostics:

```bash
lmflow plugin install lmflow-ncnn
lmflow plugin install lmflow-whisper
lmflow plugin install lmflow-llama

lmflow run --ui 127.0.0.1:8080 pipelines/see_hear_think.yaml \
  --trace see_hear_think.trace.json --diag-dot see_hear_think.dot -- \
  ncnn_param=models/vision.ncnn.param \
  ncnn_bin=models/vision.ncnn.bin \
  wav_path=samples/jfk.wav \
  whisper_model=models/ggml-tiny.en-q5_1.bin \
  llm_model=models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  output_path=see_hear_think.jsonl
```

Verified end-to-end across all 9 nodes (`SyntheticTensorSource` -> `NcnnInfer` -> `TopKClassify` + `WavAudioSource` -> `AudioVadGate` -> `WhisperTranscribe` -> `PromptTemplate` with `sticky_inputs` -> `LlamaGenerate` -> `TextStreamSink`) with `0` errors and sealed 3-symbol plugin isolation (`liblmflow_whisper.so` + `liblmflow_llama.so` running different `ggml` versions simultaneously in one process).

## Reproducible Benchmark

```bash
python3 benchmarks/run_benchmark.py \
  --cli /path/to/lmflow \
  --plugin-dir ./build \
  --model ./build/tiny_test_model.gguf \
  --max-tokens 32
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
