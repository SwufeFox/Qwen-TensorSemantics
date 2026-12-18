#include "../perception-qwen27-771/decode.cpp"

// Qwen text positions use [p,p,p,0]. The embedding API requires all four positions.
extern "C" float *forward_vectors(const float *data, int32_t count, int32_t offset) {
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) return nullptr;
    bool ok = true;
    const auto width = static_cast<size_t>(llama_model_n_embd_inp(model));
    for (int32_t i = 0; i < count && ok; ++i) {
        const llama_pos p = offset + i;
        const llama_pos pos[4] = {p, p, p, 0};
        const llama_embd row = {data + i * width, 1, width};
        const int32_t index = llama_batch_ext_add_embd(batch, 0, row);
        ok = index == i && llama_batch_ext_set_pos(batch, index, pos) &&
             llama_batch_ext_set_output_logits(batch, index, i == count - 1);
    }
    if (ok) ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    llama_batch_ext_free(batch);
    return ok ? llama_get_logits_ith(ctx, -1) : nullptr;
}
