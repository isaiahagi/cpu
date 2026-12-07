# exp_nr_quant: --no-repack shift and expert precision (KL only, no timing)

Asked by the main session on 2026-12-07 after reading `package_notes/NEXT_STEPS.md`. Part one of two. Part two is the B0 timing window, run later under its own rules. Everything here is a quality measurement under a lock that says "NOT a timing run". No download.

Labels: MEASURED, CALCULATED, CLAIMED, SOURCE-READ.

## Setup (fixed before any data)

- Program for every KL run: the unmodified MSVC build of b13024, `session2/build/stock/bin/llama-perplexity.exe`. Its logits file for the original model is `3a89c817...1d09` (`results/raw/session2_tier/kld_bin_sha256.txt`). That is the same file as mode 0 of the sparse build, so this is the reference of E2.
- Text and settings as in the E runs: `models/variants/kld_text.txt`, `-c 512 -b 512 --chunks 24 -t 8`, KL statistics over the 6,120 scored positions.
- Model: `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (original).
- Quantizer: the official b13024 `tools/llama.cpp-b13024/llama-quantize.exe` (the project's copy of the release), `--allow-requantize`, no importance matrix.
- Environment: LLAMA_ and GGML_ variables recorded at the start of the runner. At writing: `LLAMA_ARG_SPEC_TYPE=ngram-simple` (a user setting on this PC), no `LLAMA_ARG_REPACK`.

## Steps

1. **N0**: base logits file, default settings (repack on). Rule: its SHA256 must be `3a89c817...1d09`. If not, stop; nothing after it is run.
2. **N1**: `--no-repack` against the N0 base. Unlike mode 3 of the sparse build, `--no-repack` turns repacking off for all repackable weights (attention, gate, up and down), not only up.
3. **Build** three variants from the original file. Base type Q4_0, `--output-tensor-type q6_k`, `--token-embedding-type q4_0` (both as in the original), and these overrides:
   - **V1**: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` = q3_k;
   - **V2**: `ffn_gate_exps`, `ffn_up_exps` = q3_k, down unchanged (Q4_0);
   - **V3**: all three = q2_k.
4. **Verify** each variant before any KL run. Every tensor without `_exps` in its name must have the same type, the same dims and the same data SHA256 as in the original. Every expert tensor must have the stated type. A variant that fails is fixed and rebuilt, or dropped, before its KL run; the reason is reported either way.
5. **V1 to V3**: KL against the N0 base.

## Rules (written before the data)

**N1 (the E2 shift against switching repacking off).** Mean KL and same top are reported as printed. Interpretation, fixed now:
- If N1's mean KL is at least 0.0026 (half of E2's 0.005231): the difference between ggml's plain and repacked paths is at least of E2's size for what any user gets with `--no-repack`. E2 then reads as a choice between two stock paths, not as an error of the op.
- If N1's mean KL is below 0.0026: switching all repacking off moves the output less than the op's plain up path does, so E2 is not explained by this. The op's arithmetic would then be the first suspect.

Either way, N1 is not the op's configuration. It does not replace E2 in any statement about the op.

**V1 to V3 (bar set by the main session before the data).** A variant counts as a candidate only if both hold:
- mean KL <= 0.0365;
- same top >= 88 percent.
That is the Q4_0 head's level. A pass is a strong signal. A failure is inconclusive about quantizing from the original (unquantized) weights, because requantizing Q4_0 adds error on top of error. No timing in this part; expert bytes per token are CALCULATED from the tensor sizes.

**Not done here**: no download (unquantized weights need the owner's approval through the main session); no importance matrix; no thread or speed runs.
