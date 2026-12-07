"""Apply the sparse expert-up change to a COPY of llama.cpp b13024 (never to tools/src).
usage: apply_sparse.py SRC_COPY_DIR

What it changes (and nothing else):
 1. src/llama-model-loader.h/.cpp: tensor flag TENSOR_NO_REPACK. A weight with this flag is kept in the plain CPU buffer
    type instead of a CPU extra buffer type (repack, AMX, KleidiAI), so it keeps the plain row layout.
 2. src/models/smallthinker.cpp: sets TENSOR_NO_REPACK on ffn_up_exps when LLAMA_SPARSE_UP is not 0.
 3. src/llama-graph.h/.cpp: llama_sparse_up_mode() reads LLAMA_SPARSE_UP once (0 stock, 1 sparse up op, 2 dense up op,
    3 stock MUL_MAT_ID on the plain up weights). In build_moe_ffn, modes 1 and 2 compute gate first and then up with a
    ggml custom op that runs ggml's own vec_dot only for rows with gate > 0 (mode 1) or for all rows (mode 2).
Every edit is anchored on text that must occur exactly once. Line endings follow the file (the b13024 zip has CRLF).
"""
import os
import sys

src = sys.argv[1]


def patch(rel, old, new, count=1):
    p = os.path.join(src, rel)
    with open(p, encoding='utf-8', newline='') as f:
        t = f.read()
    eol = '\r\n' if '\r\n' in t else '\n'
    old = old.replace('\n', eol)
    new = new.replace('\n', eol)
    n = t.count(old)
    if n != count:
        raise SystemExit(f'{rel}: expected {count} match(es), found {n}: {old[:80]!r}')
    with open(p, 'w', encoding='utf-8', newline='') as f:
        f.write(t.replace(old, new))
    print('patched', rel)


# 1. loader flag
patch('src/llama-model-loader.h',
      '    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale\n',
      '    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale\n'
      '    static const int TENSOR_NO_REPACK       = 1 << 7; // keep the plain layout: no CPU extra buffer type (repack, AMX, KleidiAI)\n')

patch('src/llama-model-loader.cpp',
      '''        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }
''',
      '''        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        if (flags & TENSOR_NO_REPACK) {
            ggml_backend_dev_t buft_dev_cpu = ggml_backend_buft_get_device(buft);
            if (buft_dev_cpu && ggml_backend_dev_type(buft_dev_cpu) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(buft)) {
                buft = ggml_backend_dev_buffer_type(buft_dev_cpu);
            }
        }
''')

# 2. SmallThinker: plain layout for the up experts when the sparse op (or mode 3) is selected (models.h includes the loader)
patch('src/models/smallthinker.cpp',
      '        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), { n_embd, n_ff_exp, n_expert }, 0);\n',
      '        // the sparse up op reads the rows of the up experts in the plain layout\n'
      '        const int up_flags  = llama_sparse_up_mode() != 0 ? llama_model_loader::TENSOR_NO_REPACK : 0;\n'
      '        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), { n_embd, n_ff_exp, n_expert }, up_flags);\n')

# 3. graph
patch('src/llama-graph.h',
      '''    LLM_FFN_SITU,           // kimi-k3
};
''',
      '''    LLM_FFN_SITU,           // kimi-k3
};

// LLAMA_SPARSE_UP: 0 stock, 1 MoE up only for rows with gate > 0 (ReLU-gated experts), 2 the same op for all rows,
// 3 stock MUL_MAT_ID on the plain (not repacked) up weights
int llama_sparse_up_mode();
''')

patch('src/llama-graph.cpp',
      '#include "llama-memory-recurrent.h"\n',
      '#include "llama-memory-recurrent.h"\n\n#include "ggml-backend.h"\n#ifdef GGML_USE_CPU\n#include "ggml-cpu.h"\n#endif\n')

patch('src/llama-graph.cpp',
      '#include <unordered_set>\n',
      '#include <unordered_set>\n#include <mutex>\n')

SPARSE_OP = r'''//
// sparse MoE up (LLAMA_SPARSE_UP)
//

int llama_sparse_up_mode() {
    static const int mode = [] {
        const char * env = getenv("LLAMA_SPARSE_UP");
        int m = env ? atoi(env) : 0;
        if (m < 0 || m > 3) {
            LLAMA_LOG_WARN("llama_sparse_up_mode: invalid LLAMA_SPARSE_UP = %s, using 0\n", env);
            m = 0;
        }
        static const char * names[] = { "stock", "sparse up op", "dense up op", "stock MUL_MAT_ID, plain up weights" };
        LLAMA_LOG_INFO("llama_sparse_up_mode: LLAMA_SPARSE_UP = %d (%s)\n", m, names[m]);
        return m;
    }();
    return mode;
}

#ifdef GGML_USE_CPU

// up to this many (row, slot, token) items the work is split by exact counts of active items
static constexpr int64_t LLAMA_SPARSE_UP_EXACT_MAX = 32768;

namespace {
struct llama_sparse_up_pair {
    size_t  g_off; // offset of the (slot, token) column in gate
    size_t  d_off; // offset of the (slot, token) column in dst
    size_t  x_off; // offset of the x row
    int64_t xr;    // index of the quantized x row
};

struct llama_sparse_up_scratch {
    std::vector<int64_t>              off;   // [n_expert + 1] first pair of each expert in pairs
    std::vector<int64_t>              pos;
    std::vector<int32_t>              pairs; // t*n_used + k, grouped by expert
    std::vector<llama_sparse_up_pair> info;  // [n_tokens*n_used]
    std::vector<uint8_t>              xq;    // x rows in vec_dot_type
    std::vector<uint32_t>             stamp; // xq row r is valid if stamp[r] == call
    uint32_t                          call = 0;
};
}

// mode 1: dst[j, k, t] = vec_dot(row j of expert ids[k, t], x[:, k % ne11, t]) if gate[j, k, t] > 0, else 0
// mode 2: the same for every row
// x is converted with from_float of vec_dot_type and the rows use vec_dot, as in the plain MUL_MAT_ID
static void llama_sparse_up_compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const bool dense = (intptr_t) userdata == 2;

    const ggml_tensor * w   = dst->src[0]; // [n_embd, n_ff, n_expert], plain layout
    const ggml_tensor * x   = dst->src[1]; // [n_embd, ne11, n_tokens], F32
    const ggml_tensor * g   = dst->src[2]; // [n_ff, n_used, n_tokens], F32
    const ggml_tensor * ids = dst->src[3]; // [n_used, n_tokens], I32

    const int64_t K    = w->ne[0];
    const int64_t N    = w->ne[1];
    const int64_t E    = w->ne[2];
    const int64_t U    = ids->ne[0];
    const int64_t T    = ids->ne[1];
    const int64_t ne11 = x->ne[1];

    const ggml_type_traits_cpu * tw         = ggml_get_type_traits_cpu(w->type);
    const ggml_vec_dot_t         vec_dot    = tw->vec_dot;
    const ggml_from_float_t      from_float = ggml_get_type_traits_cpu(tw->vec_dot_type)->from_float;
    const size_t                 q_row      = ggml_row_size(tw->vec_dot_type, K);

    static thread_local llama_sparse_up_scratch s;

    if (++s.call == 0) {
        std::fill(s.stamp.begin(), s.stamp.end(), 0);
        s.call = 1;
    }
    if (s.stamp.size() < (size_t) (T*ne11)) {
        s.stamp.resize((size_t) (T*ne11), 0);
    }
    if (s.xq.size() < (size_t) (T*ne11)*q_row) {
        s.xq.resize((size_t) (T*ne11)*q_row);
    }

    // group the (token, slot) pairs by expert; every thread builds the same lists
    s.off.assign((size_t) E + 1, 0);
    s.pairs.resize((size_t) (T*U));
    s.info.resize((size_t) (T*U));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < U; ++k) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) k*ids->nb[0] + (size_t) t*ids->nb[1]);
            GGML_ASSERT(e >= -1 && e < E);
            llama_sparse_up_pair & pi = s.info[(size_t) (t*U + k)];
            pi.g_off = (size_t) k*g->nb[1] + (size_t) t*g->nb[2];
            pi.d_off = (size_t) k*dst->nb[1] + (size_t) t*dst->nb[2];
            pi.x_off = (size_t) (k % ne11)*x->nb[1] + (size_t) t*x->nb[2];
            pi.xr    = t*ne11 + k % ne11;
            if (e >= 0) {
                s.off[(size_t) e + 1]++;
            } else if ((t*U + k) % nth == ith) {
                // no expert: zero row, as MUL_MAT_ID does
                memset((char *) dst->data + pi.d_off, 0, (size_t) N*sizeof(float));
            }
        }
    }
    for (int64_t e = 0; e < E; ++e) {
        s.off[(size_t) e + 1] += s.off[(size_t) e];
    }
    s.pos.assign(s.off.begin(), s.off.end() - 1);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < U; ++k) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t) k*ids->nb[0] + (size_t) t*ids->nb[1]);
            if (e >= 0) {
                s.pairs[(size_t) s.pos[(size_t) e]++] = (int32_t) (t*U + k);
            }
        }
    }

    const char * wd = (const char *) w->data;
    const char * xd = (const char *) x->data;
    const char * gd = (const char *) g->data;
    char       * dd = (char *) dst->data;

    auto x_q = [&](const llama_sparse_up_pair & pi) -> const void * {
        uint8_t * q = s.xq.data() + (size_t) pi.xr*q_row;
        if (s.stamp[(size_t) pi.xr] != s.call) {
            from_float((const float *) (xd + pi.x_off), q, K);
            s.stamp[(size_t) pi.xr] = s.call;
        }
        return q;
    };
    auto gate_at = [&](const llama_sparse_up_pair & pi, int64_t j) -> float {
        return *(const float *) (gd + pi.g_off + (size_t) j*g->nb[0]);
    };

    // items in a fixed order: expert e, row j, pair p of expert e
    const int64_t n_items = s.off[(size_t) E]*N;

    if (!dense && n_items <= LLAMA_SPARSE_UP_EXACT_MAX) {
        // each thread gets the same number of active items; an inactive item goes to the thread of the next active item
        int64_t n_act = 0;
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t p = s.off[(size_t) e]; p < s.off[(size_t) e + 1]; ++p) {
                const llama_sparse_up_pair & pi = s.info[(size_t) s.pairs[(size_t) p]];
                for (int64_t j = 0; j < N; ++j) {
                    n_act += gate_at(pi, j) > 0.0f;
                }
            }
        }
        const int64_t c0   = n_act*ith/nth;
        const int64_t c1   = n_act*(ith + 1)/nth;
        const bool    last = ith == nth - 1;

        int64_t i_act = 0;
        for (int64_t e = 0; e < E; ++e) {
            if (s.off[(size_t) e] == s.off[(size_t) e + 1]) {
                continue;
            }
            for (int64_t j = 0; j < N; ++j) {
                if (i_act >= c1 && !last) {
                    return;
                }
                const char * row = wd + (size_t) e*w->nb[2] + (size_t) j*w->nb[1];
                for (int64_t p = s.off[(size_t) e]; p < s.off[(size_t) e + 1]; ++p) {
                    const llama_sparse_up_pair & pi = s.info[(size_t) s.pairs[(size_t) p]];
                    float * d = (float *) (dd + pi.d_off + (size_t) j*dst->nb[0]);
                    if (gate_at(pi, j) > 0.0f) {
                        if (i_act >= c0 && i_act < c1) {
                            vec_dot((int) K, d, 0, row, 0, x_q(pi), 0, 1);
                        }
                        i_act++;
                    } else if ((i_act >= c0 && i_act < c1) || (last && i_act == n_act)) {
                        *d = 0.0f;
                    }
                }
            }
        }
        return;
    }

    // each thread gets the same number of items
    const int64_t i0 = n_items*ith/nth;
    const int64_t i1 = n_items*(ith + 1)/nth;

    int64_t base = 0;
    for (int64_t e = 0; e < E && base < i1; ++e) {
        const int64_t c = s.off[(size_t) e + 1] - s.off[(size_t) e];
        if (c == 0) {
            continue;
        }
        const int64_t n_e = c*N;
        if (base + n_e > i0) {
            const int64_t lo = std::max<int64_t>(i0 - base, 0);
            const int64_t hi = std::min<int64_t>(i1 - base, n_e);
            for (int64_t q = lo; q < hi; ) {
                const int64_t j  = q / c;
                const int64_t p0 = q % c;
                const int64_t p1 = std::min<int64_t>(c, p0 + (hi - q));
                const char * row = wd + (size_t) e*w->nb[2] + (size_t) j*w->nb[1];
                for (int64_t p = p0; p < p1; ++p) {
                    const llama_sparse_up_pair & pi = s.info[(size_t) s.pairs[(size_t) (s.off[(size_t) e] + p)]];
                    float * d = (float *) (dd + pi.d_off + (size_t) j*dst->nb[0]);
                    if (dense || gate_at(pi, j) > 0.0f) {
                        vec_dot((int) K, d, 0, row, 0, x_q(pi), 0, 1);
                    } else {
                        *d = 0.0f;
                    }
                }
                q += p1 - p0;
            }
        }
        base += n_e;
    }
}

// up = up_exps x x for the experts in ids, computed only where gate > 0 (mode 1) or everywhere (mode 2); 0 elsewhere
static ggml_tensor * llama_sparse_up_build(ggml_context * ctx, ggml_tensor * up_exps, ggml_tensor * x, ggml_tensor * gate, ggml_tensor * ids, int mode) {
    const ggml_type_traits_cpu * tw = ggml_get_type_traits_cpu(up_exps->type);
    GGML_ASSERT(mode == 1 || mode == 2);
    GGML_ASSERT(tw->vec_dot != nullptr && tw->nrows == 1 && ggml_get_type_traits_cpu(tw->vec_dot_type)->from_float != nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[0] == up_exps->ne[0] && x->ne[3] == 1);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && gate->ne[0] == up_exps->ne[1] && gate->ne[1] == ids->ne[0] && gate->ne[2] == ids->ne[1] && gate->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && x->ne[2] == ids->ne[1] && ids->ne[2] == 1);
    // the op reads plain rows: a weight in a CPU extra buffer (repack) has tensor->extra set
    GGML_ASSERT(up_exps->extra == nullptr && (up_exps->buffer == nullptr || ggml_backend_buffer_is_host(up_exps->buffer)));

    ggml_tensor * args[4] = { up_exps, x, gate, ids };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[0], gate->ne[1], gate->ne[2], 1, args, 4,
            llama_sparse_up_compute, GGML_N_TASKS_MAX, (void *) (intptr_t) mode);
}

#else

static ggml_tensor * llama_sparse_up_build(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int) {
    GGML_ABORT("LLAMA_SPARSE_UP needs the CPU backend");
}

#endif // GGML_USE_CPU

'''

patch('src/llama-graph.cpp',
      '''ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
''',
      SPARSE_OP + '''ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
''')

patch('src/llama-graph.cpp',
      '''    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
''',
      '''    // LLAMA_SPARSE_UP = 1 or 2: gate first, then up with llama_sparse_up_build
    const int sparse_up_mode = llama_sparse_up_mode();
    bool sparse_up = false;
    if (sparse_up_mode == 1 || sparse_up_mode == 2) {
#ifdef GGML_USE_CPU
        sparse_up = arch == LLM_ARCH_SMALLTHINKER && type_op == LLM_FFN_RELU && up_exps && gate_exps && !gate_up_exps &&
            !up_exps_b && !gate_exps_b && !weight_before_ffn &&
            get_weight_scale(up_exps) == nullptr && get_input_scale(up_exps) == nullptr &&
            (hdmd == nullptr || hdmd->rot.find(up_exps) == hdmd->rot.end());
        for (const auto & lora : *loras) {
            sparse_up = sparse_up && lora.first->get_weight(up_exps) == nullptr;
        }
#endif
        if (!sparse_up) {
            static std::once_flag once;
            std::call_once(once, [] {
                LLAMA_LOG_WARN("build_moe_ffn: LLAMA_SPARSE_UP is set, but this MoE layer does not qualify: using MUL_MAT_ID for up\\n");
            });
        }
    }

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
''')

patch('src/llama-graph.cpp',
      '''        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
''',
      '''        } else if (sparse_up && mm_ids == nullptr) {
            // gate first: the up op skips the rows where gate <= 0
            ggml_tensor * x = cur;
            cur = build_lora_mm_id(gate_exps, x, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
            cb(cur, "ffn_moe_gate", il);

            up = llama_sparse_up_build(ctx0, up_exps, x, cur, ids, sparse_up_mode);
            cb(up, "ffn_moe_up", il);

            static std::once_flag once;
            std::call_once(once, [&] {
                LLAMA_LOG_INFO("build_moe_ffn: up of the MoE layers computed by the %s up op (LLAMA_SPARSE_UP = %d)\\n",
                        sparse_up_mode == 1 ? "sparse" : "dense", sparse_up_mode);
            });
        } else {
            if (sparse_up) {
                static std::once_flag once;
                std::call_once(once, [] {
                    LLAMA_LOG_WARN("build_moe_ffn: LLAMA_SPARSE_UP is set, but the MoE cache is in use: using MUL_MAT_ID for up\\n");
                });
            }
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
''')

print('done')
