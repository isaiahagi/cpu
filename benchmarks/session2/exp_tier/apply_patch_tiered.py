"""Apply the tiered-head patch to a COPY of llama.cpp b13024 (never to tools/src). usage: apply_patch_tiered.py SRC_COPY_DIR
It is the exp_prune pruned-head patch extended with an optional low-bit tail (session2/exp_tier). Changes, and nothing else:
 1. llama-model.h: members of llama_model: output_pruned, output_tail (tensors), pruned_head_ids (kept ids), head_perm
    (token id of every row of the head's output, kept rows then tail rows) and use_pruned_head (decided once at load).
 2. models/smallthinker.cpp: if the GGUF has "pruned_head.ids", load "output.pruned" ({n_embd, N}); if it also has
    "tiered_head.tail_ids", load "output.tail" ({n_embd, n_vocab - N}) and check that the two id lists partition the vocabulary.
    use_pruned_head = true unless the environment variable LLAMA_PRUNED_HEAD is "0". The graph then computes the kept rows (and the
    tail rows, concatenated after them) instead of "output".
 3. llama-context.cpp: when use_pruned_head, copy the head output and spread it into the full-vocabulary logits through
    head_perm (ids not in head_perm get -inf; with a tail, every id is in head_perm)."""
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
      '    struct ggml_tensor * output_tail     = nullptr; // session2 patch: all other rows, low-bit (tiered head)\n'
      '    std::vector<int32_t> pruned_head_ids;            // session2 patch: token id of each row of output_pruned\n'
      '    std::vector<int32_t> head_perm;                  // session2 patch: token id of each row of the head output\n'
      '    bool use_pruned_head = false;                    // session2 patch: decided once at load\n')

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

    // session2 patch: pruned output head (kept rows of output, byte copies) and optional low-bit tail (tiered head)
    {
        const int64_t kid = gguf_find_key(ml.metadata, "pruned_head.ids");
        if (kid >= 0) {
            GGML_ASSERT(gguf_get_arr_type(ml.metadata, kid) == GGUF_TYPE_INT32);
            const size_t n_keep = gguf_get_arr_n(ml.metadata, kid);
            const int32_t * ids = (const int32_t *) gguf_get_arr_data(ml.metadata, kid);
            pruned_head_ids.assign(ids, ids + n_keep);
            std::vector<char> seen(n_vocab, 0);
            for (size_t j = 0; j < n_keep; ++j) {
                GGML_ASSERT(ids[j] >= 0 && ids[j] < n_vocab && (j == 0 || ids[j] > ids[j - 1]));
                seen[ids[j]] = 1;
            }
            output_pruned = create_tensor(tn(LLM_TENSOR_OUTPUT, "pruned"), {n_embd, (int64_t) n_keep}, 0);
            head_perm = pruned_head_ids;
            const int64_t tid = gguf_find_key(ml.metadata, "tiered_head.tail_ids");
            if (tid >= 0) {
                GGML_ASSERT(gguf_get_arr_type(ml.metadata, tid) == GGUF_TYPE_INT32);
                const size_t n_tail = gguf_get_arr_n(ml.metadata, tid);
                const int32_t * tids = (const int32_t *) gguf_get_arr_data(ml.metadata, tid);
                GGML_ASSERT(n_keep + n_tail == (size_t) n_vocab);
                for (size_t j = 0; j < n_tail; ++j) {
                    GGML_ASSERT(tids[j] >= 0 && tids[j] < n_vocab && (j == 0 || tids[j] > tids[j - 1]) && !seen[tids[j]]);
                }
                output_tail = create_tensor(tn(LLM_TENSOR_OUTPUT, "tail"), {n_embd, (int64_t) n_tail}, 0);
                head_perm.insert(head_perm.end(), tids, tids + n_tail);
            }
            const char * e = getenv("LLAMA_PRUNED_HEAD");
            use_pruned_head = !(e && atoi(e) == 0);
            LLAMA_LOG_INFO("%s: pruned output head: %zu exact rows of %d%s; %s\\n", __func__, n_keep, (int) n_vocab,
                           output_tail ? " + low-bit tail" : "", use_pruned_head ? "in use" : "off (LLAMA_PRUNED_HEAD=0)");
        }
    }
''')

patch('src/models/smallthinker.cpp',
      '''    // lm_head
    cur = build_lora_mm(model.output, cur);
''',
      '''    // lm_head (session2 patch: pruned / tiered head when model.use_pruned_head)
    if (model.use_pruned_head) {
        ggml_tensor * k = build_lora_mm(model.output_pruned, cur);
        if (model.output_tail) {
            ggml_tensor * t = build_lora_mm(model.output_tail, cur);
            cur = ggml_concat(ctx0, k, t, 0);
        } else {
            cur = k;
        }
    } else {
        cur = build_lora_mm(model.output, cur);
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
                if (model.use_pruned_head) {
                    // session2 patch: pruned / tiered output head. Row j of t_logits belongs to token head_perm[j].
                    const auto & ids = model.head_perm;
                    GGML_ASSERT((int64_t) ids.size() == t_logits->ne[0]);
                    static thread_local std::vector<float> tmp;
                    tmp.resize((size_t) n_outputs*ids.size());
                    ggml_backend_sched_synchronize(sched.get());
                    ggml_backend_tensor_get(t_logits, tmp.data(), 0, tmp.size()*sizeof(float));
                    for (int64_t r = 0; r < n_outputs; ++r) {
                        float * dst = logits_out + r*n_vocab;
                        if ((int64_t) ids.size() != n_vocab) {
                            std::fill(dst, dst + n_vocab, -INFINITY);
                        }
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
