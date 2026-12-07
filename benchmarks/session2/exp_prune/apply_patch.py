"""Apply the pruned-head patch to a COPY of llama.cpp b13024 (never to tools/src). usage: apply_patch.py SRC_COPY_DIR
What it changes (and nothing else):
 1. llama-model.h: two new members of llama_model: output_pruned (tensor) and pruned_head_ids (kept token ids).
 2. models/smallthinker.cpp: if the GGUF has the metadata array "pruned_head.ids", load the tensor "output.pruned"
    ({n_embd, N}); the graph uses it instead of "output" unless the environment variable LLAMA_PRUNED_HEAD is "0".
 3. llama-context.cpp: when the logits tensor has N < n_vocab rows, copy it and spread it into the full-vocabulary logits
    buffer (kept ids get their logit, every other id gets -inf)."""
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


patch('src/llama-model.h',
      '    struct ggml_tensor * output          = nullptr;\n',
      '    struct ggml_tensor * output          = nullptr;\n'
      '    struct ggml_tensor * output_pruned   = nullptr; // session2 patch: kept rows of output (see pruned_head_ids)\n'
      '    std::vector<int32_t> pruned_head_ids;            // session2 patch: token id of each row of output_pruned\n')

patch('src/models/smallthinker.cpp',
      '#include "models.h"\n',
      '#include "models.h"\n\n#include "gguf.h"\n#include "llama-impl.h"\n#include "llama-model-loader.h"\n\n#include <cstdlib>\n')

patch('src/models/smallthinker.cpp',
      'void llama_model_smallthinker::load_arch_tensors(llama_model_loader &) {\n    LLAMA_LOAD_LOCALS;\n',
      'void llama_model_smallthinker::load_arch_tensors(llama_model_loader & ml) {\n    LLAMA_LOAD_LOCALS;\n')

patch('src/models/smallthinker.cpp',
      '''    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }
''',
      '''    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // session2 patch: pruned output head (rows of output copied byte for byte for a list of kept token ids)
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

patch('src/models/smallthinker.cpp',
      '''    // lm_head
    cur = build_lora_mm(model.output, cur);
''',
      '''    // lm_head (session2 patch: the pruned head, unless LLAMA_PRUNED_HEAD=0)
    {
        const char * e = getenv("LLAMA_PRUNED_HEAD");
        const bool use_pruned = model.output_pruned != nullptr && !(e && atoi(e) == 0);
        cur = build_lora_mm(use_pruned ? model.output_pruned : model.output, cur);
    }
''')

patch('src/llama-context.cpp',
      '''            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
''',
      '''            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                if (t_logits->ne[0] != n_vocab) {
                    // session2 patch: pruned output head. t_logits holds one row per kept token id; spread into the full vocabulary.
                    const auto & ids = model.pruned_head_ids;
                    GGML_ASSERT((int64_t) ids.size() == t_logits->ne[0]);
                    static thread_local std::vector<float> tmp;
                    tmp.resize((size_t) n_outputs*ids.size());
                    ggml_backend_sched_synchronize(sched.get());
                    ggml_backend_tensor_get(t_logits, tmp.data(), 0, tmp.size()*sizeof(float));
                    for (int64_t r = 0; r < n_outputs; ++r) {
                        float * dst = logits_out + r*n_vocab;
                        std::fill(dst, dst + n_vocab, -INFINITY);
                        const float * s = tmp.data() + (size_t) r*ids.size();
                        for (size_t j = 0; j < ids.size(); ++j) {
                            dst[ids[j]] = s[j];
                        }
                    }
                } else {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
            }
''')
print('done')
