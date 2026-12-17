// Compiled only on the Colab GPU host against the pinned llama.cpp release.
#include <llama.h>
#include <cstdint>

namespace {
llama_model *model;
llama_context *ctx;
}

extern "C" int init_model(const char *path, uint32_t n_ctx) {
    llama_backend_init();
    if (!llama_supports_gpu_offload()) return 1;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    model = llama_model_load_from_file(path, mp);
    if (!model) return 2;
    if (llama_model_n_embd(model) != 5120 || llama_model_n_layer(model) != 64 ||
        llama_model_n_ctx_train(model) != int(n_ctx)) return 3;
    const auto *vocab = llama_model_get_vocab(model);
    if (llama_vocab_n_tokens(vocab) != 248320 || !llama_vocab_is_eog(vocab, 248046) ||
        !llama_vocab_is_eog(vocab, 248044)) return 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_seq_max = 1;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    ctx = llama_init_from_model(model, cp);
    if (!ctx || llama_n_ctx(ctx) != n_ctx) return 5;
    return 0;
}

extern "C" void clear_context() {
    llama_memory_clear(llama_get_memory(ctx), true);
}

extern "C" float *forward_ids(int32_t *ids, int32_t count) {
    if (llama_decode(ctx, llama_batch_get_one(ids, count))) return nullptr;
    return llama_get_logits_ith(ctx, -1);
}

extern "C" const char *token_text(int32_t id) {
    return llama_vocab_get_text(llama_model_get_vocab(model), id);
}

extern "C" void release_model() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    llama_backend_free();
}
