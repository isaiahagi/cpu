"""Patch v2 for Qwen3.5 (after apply_patch_q35.py): the MTP draft head also uses the pruned head.
Only when the MTP block has no own head (shared_head_head) and there is no d2t trim. LLAMA_PRUNED_HEAD=0 turns off both heads,
LLAMA_PRUNED_HEAD_MTP=0 only the MTP one. The draft's N logits are spread to the full vocabulary by the same llama-context code.
usage: apply_patch_q35_mtp.py SRC_COPY_DIR"""
import os, sys
src = sys.argv[1]
p = os.path.join(src, 'src', 'models', 'qwen35.cpp')
t = open(p, encoding='utf-8', newline='').read()
old = '''    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
'''
new = '''    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    // session2 patch v2: the MTP draft head uses the pruned head too (LLAMA_PRUNED_HEAD=0 or LLAMA_PRUNED_HEAD_MTP=0 keep the full head)
    if (!layer.nextn.shared_head_head && !model.d2t && model.output_pruned) {
        const char * e1 = getenv("LLAMA_PRUNED_HEAD");
        const char * e2 = getenv("LLAMA_PRUNED_HEAD_MTP");
        if (!(e1 && atoi(e1) == 0) && !(e2 && atoi(e2) == 0)) {
            head_w = model.output_pruned;
        }
    }
'''
assert t.count(old) == 1, t.count(old)
open(p, 'w', encoding='utf-8', newline='').write(t.replace(old, new))
print('patched qwen35.cpp (v2: MTP head)')
