#include <lmflow/plugin.hpp>

#include "llama_generate.hpp"
#include "prompt_source.hpp"
#include "prompt_template.hpp"
#include "text_stream_sink.hpp"

namespace lmflow_llama {
LMFLOW_REGISTER_KERNEL(LlamaGenerate);
LMFLOW_REGISTER_KERNEL(PromptTemplate);
LMFLOW_REGISTER_KERNEL(PromptSource);
LMFLOW_REGISTER_KERNEL(TextStreamSink);
}  // namespace lmflow_llama

LMFLOW_DEFINE_KERNEL_PLUGIN()
