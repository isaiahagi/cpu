"""Extend the session2 pruned-head patch to Qwen3.5 (arch qwen35). Run AFTER exp_prune/apply_patch.py on the same COPY of b13024.
usage: apply_patch_q35.py SRC_COPY_DIR
Changes src/models/qwen35.cpp only:
 1. load_arch_tensors: if the GGUF has metadata "pruned_head.ids", load tensor "output.pruned" ({n_embd, N}).
 2. main graph LM head: use output.pruned instead of output unless LLAMA_PRUNED_HEAD=0.
The MTP draft head is NOT changed (it keeps the full head, so its logits stay full-vocabulary).
The spreading of N logits into the full vocabulary is the llama-context.cpp part of exp_prune/apply_patch.py (generic)."""
import os, sys

src = sys.argv[1]


def patch(rel, old, new, count=1):
    p = os.path.join(src, rel)
    t = open(p, encoding='utf-8', newline='').read()
    n = t.count(old)
    if n != count:
        raise SystemExit(f'{rel}: expected {count} match(es), found {n}: {old[:80]!r}')
    open(p, 'w', encoding='utf-8', newline='').write(t.replace(old, new))
    print('patched', rel)


# the context patch must already be there
assert 'session2 patch: pruned output head' in open(os.path.join(src, 'src', 'llama-context.cpp'), encoding='utf-8').read(), 'run exp_prune/apply_patch.py first'

R = 'src/models/qwen35.cpp'
patch(R, '#include "models.h"\n#include "llama-memory-recurrent.h"\n',
      '#include "models.h"\n#include "llama-memory-recurrent.h"\n\n#include "gguf.h"\n#include "llama-impl.h"\n#include "llama-model-loader.h"\n\n#include <cstdlib>\n')

patch(R, '''        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }
''', '''        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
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
                output_pruned = create_tensor(tn(LLM_TENSOR_OUTPUT, "pruned"), { n_embd, (int64_t) n_keep }, 0);
                LLAMA_LOG_INFO("%s: pruned output head: %zu of %d rows\\n", __func__, n_keep, (int) n_vocab);
            }
        }
    }
''')

patch(R, '''    // LM head
    cur = build_lora_mm(model.output, cur);
''', '''    // LM head (session2 patch: the pruned head, unless LLAMA_PRUNED_HEAD=0)
    {
        const char * e = getenv("LLAMA_PRUNED_HEAD");
        const bool use_pruned = model.output_pruned != nullptr && !(e && atoi(e) == 0);
        cur = build_lora_mm(use_pruned ? model.output_pruned : model.output, cur);
    }
''')
print('done')
