"""Patch v4 of the session2 llama.cpp copy: expert masking for arch qwen4exp.
If the GGUF has blk.N.exp_probs_b.bias (F32 [n_expert], the expert's RANK by use, 0 = most used) and the environment variable
LLAMA_EXPERT_KEEP=K is set with K < n_expert, the router never selects experts of rank >= K: selection bias
step(rank - (K - 0.5)) * -1e30 is added to the softmax probabilities before top-k (the weights of the chosen experts come from the
unbiased probabilities and are renormalised, as without the patch). Without the variable the tensor is loaded and not used.
usage: apply_patch_qwen4mask.py SRC_COPY_DIR"""
import os, sys
p = os.path.join(sys.argv[1], 'src', 'models', 'qwen4exp.cpp')
t = open(p, encoding='utf-8', newline='').read()
def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:70]); t = t.replace(old, new)
if '#include <cstdlib>' not in t:
    rep('#include "models.h"\n', '#include "models.h"\n\n#include <cstdlib>\n')
rep('''        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
''', '''        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        // session2 patch v4: expert rank by use (optional), see build_layer_ffn
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", il), { n_expert }, flags | TENSOR_NOT_REQUIRED);
''')
rep('''    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
''', '''    // session2 patch v4: keep only the K most used experts of this layer when LLAMA_EXPERT_KEEP=K is set
    ggml_tensor * sel_bias = nullptr;
    if (model.layers[il].ffn_exp_probs_b != nullptr) {
        const char * e = getenv("LLAMA_EXPERT_KEEP");
        const int keep = e ? atoi(e) : 0;
        if (keep > 0 && keep < (int) n_expert) {
            ggml_tensor * r = ggml_scale_bias(ctx0, model.layers[il].ffn_exp_probs_b, 1.0f, -((float) keep - 0.5f));
            sel_bias = ggml_scale(ctx0, ggml_step(ctx0, r), -1e30f);
            cb(sel_bias, "ffn_moe_keep_bias", il);
        }
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            sel_bias,
''')
open(p, 'w', encoding='utf-8', newline='').write(t)
print('patched qwen4exp.cpp (v4: expert keep mask)')
