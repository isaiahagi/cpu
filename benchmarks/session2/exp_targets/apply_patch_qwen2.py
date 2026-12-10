"""Patch v3 of the session2 pruned head: arch qwen2 (DeepSeek-R1-Distill-Qwen, Qwen2.5). Run after exp_prune/apply_patch.py
(the generic llama-context part). Loads "output.pruned" when the GGUF has "pruned_head.ids"; the LM head uses it unless
LLAMA_PRUNED_HEAD=0 or the model has an output bias. usage: apply_patch_qwen2.py SRC_COPY_DIR"""
import os, sys
p = os.path.join(sys.argv[1], 'src', 'models', 'qwen2.cpp')
t = open(p, encoding='utf-8', newline='').read()
def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:60]); t = t.replace(old, new)
rep('#include "models.h"\n', '#include "models.h"\n\n#include "gguf.h"\n#include "llama-impl.h"\n#include "llama-model-loader.h"\n\n#include <cstdlib>\n')
rep('void llama_model_qwen2::load_arch_tensors(llama_model_loader &) {', 'void llama_model_qwen2::load_arch_tensors(llama_model_loader & ml) {')
rep('''    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }
''', '''    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // session2 patch: pruned output head (rows of the head copied byte for byte for a list of kept token ids)
    {
        const int64_t kid = gguf_find_key(ml.metadata, "pruned_head.ids");
        if (kid >= 0) {
            GGML_ASSERT(gguf_get_arr_type(ml.metadata, kid) == GGUF_TYPE_INT32);
            const size_t n_keep = gguf_get_arr_n(ml.metadata, kid);
            const int32_t * ids = (const int32_t *) gguf_get_arr_data(ml.metadata, kid);
            pruned_head_ids.assign(ids, ids + n_keep);
            for (size_t j = 0; j < n_keep; ++j) {
                GGML_ASSERT(ids[j] >= 0 && ids[j] < n_vocab && (j == 0 || ids[j] > ids[j - 1]));
            }
            output_pruned = create_tensor(tn(LLM_TENSOR_OUTPUT, "pruned"), {n_embd, (int64_t) n_keep}, 0);
            LLAMA_LOG_INFO("%s: pruned output head: %zu of %d rows\\n", __func__, n_keep, (int) n_vocab);
        }
    }
''')
rep('''    // lm_head
    cur = build_lora_mm(model.output, cur);
''', '''    // lm_head (session2 patch: the pruned head, unless LLAMA_PRUNED_HEAD=0 or the head has a bias)
    {
        const char * e = getenv("LLAMA_PRUNED_HEAD");
        const bool use_pruned = model.output_pruned != nullptr && model.output_b == nullptr && !(e && atoi(e) == 0);
        cur = build_lora_mm(use_pruned ? model.output_pruned : model.output, cur);
    }
''')
open(p, 'w', encoding='utf-8', newline='').write(t)
print('patched qwen2.cpp')
