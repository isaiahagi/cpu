# Experiment: the owner's model targets (gpt-oss-20b, Qwen4-35B-A3B, DeepSeek-R1, Gemma 4 12B)

Status: rules written 2026-12-10 about 10:35 local, BEFORE any speed data for these four targets (the Qwen4 survey value 8.1 from Phase 3 is the only earlier number).

## Targets (the owner's words, 2026-12-10)
- gpt-oss-20b: "get that model to run on our computer to at least 0-10 tok/s".
- Qwen4-35B-A3B: "at least 20 or more tok/s".
- DeepSeek R1 model: "80+ tok/s".
- Gemma 4 12B: "at least 90 tok/s".

## What the files say (MEASURED from the GGUF headers) and the CALCULATED ceilings (model: ms/token = MB/37 + 1.04)
| model | file | bytes read per generated token | plain ceiling |
|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B Q4_0 (ggml-org) | 1.07 GB | layers 737.6 MB + head 191.4 MB (Q6_K, not tied) = 929 MB | 38.3 tok/s |
| Qwen4-35B-A3B UD-IQ1_S (unsloth, 2 parts) | 21.3 GB | per-layer n-gram table 11.5 GB is read a few rows per token; experts 7.85 GB (8 of 256 per layer used: about 245 MB per token); dense layers about 1.3 GB; head 286 MB: about 1.8 GB | about 20 tok/s if the 9.7 GB that every token can touch stays in RAM |
| gpt-oss-20b MXFP4 (ggml-org) | 12.1 GB | to be read from the header after the download | |
| Gemma 4 12B QAT UD-Q4_K_XL (unsloth) | 6.7 GB | dense: about the whole file | about 5 tok/s |

Physical limits stated before any data:
- **Gemma 4 12B cannot reach 90 tokens/s on this PC.** 90 x 6.7 GB = about 600 GB/s of reads, against 41.7 GB/s measured. Even an ideal speculation that accepts 8 drafts every time would stay far below 90. The experiment reports the best speed it reaches and says so.
- **DeepSeek-R1 1.5B at 80 needs <= about 424 MB per token** (12.5 ms - 1.04 ms, x 37). With 4-bit layers (738 MB) it cannot reach it plain. 2-bit layers (about 340 MB) plus a 65,536-row head (82 MB) give about 81 (CALCULATED), with a large expected quality cost. Speculation can raise the writing speed on repetitive text.
- **Qwen4 at 20 is at the calculated ceiling** if the hot part fits in RAM; its own MTP layer (in the file) is the lever above it.

## Levers per target (tried in this order)
- gpt-oss-20b: run it (mmap, 4 to 8 threads); if it does not run well, fewer threads or a shorter context; then its EAGLE-3 draft (`eagle3-gpt-oss-20b-Q8_0.gguf`, ggml-org).
- Qwen4: Brave and Discord are closed now (they were open in the Phase 3 survey); threads 4 to 8; MTP draft (`--spec-type draft-mtp`, n-max 1 to 3).
- R1 1.5B: Q4_0 repack path; pruned head (kept lists built with R1's own tokenizer, AutoMapper-free recipe); 2-bit layers (unsloth UD-IQ2 files); n-gram speculation (`ngram-mod`) on reasoning text.
- Gemma 4 12B: plain; its own MTP draft (`mtp-gemma-4-12B-it.gguf`).

## Rules (written before data)
- Speed = `llama-server` writing speed (`timings.predicted_per_second`), one slot, greedy, thinking per model default unless stated, `chat_bench.py` protocol (prompts from `exp_q35/prompts_chat.txt`, rounds shuffled, `LLAMA_ARG_SPEC_TYPE` removed unless the config sets speculation itself). Pilots (one launch) choose settings and are labelled pilot.
- A target is **reached** if the mean over all replies of a formal run is >= the target AND every round's mean is >= the target. A speculation setting's number is always reported as speculation, with the share of drafted tokens accepted and whether the text matched the plain text.
- gpt-oss-20b "runs" = it completes three 256-token chat replies with readable text; its speed is reported whatever it is.
- Any lossy lever (pruned head, 2-bit layers) is reported with a quality number: the 30-question GSM8K part at least (no thinking where the model allows it), against the same model's 4-bit file.
- Memory: free RAM before each launch is recorded; a run where Windows reports less than 1 GB free is marked.

## Qwen4: expert masking (rules written 2026-12-10 about 12:42, after the pilot, before any masked data)
Pilot (one launch, 2 prompts, 160 tokens, 6 threads): plain 7.8 and 8.2 tokens/s, MTP (2 drafts) 7.2 and 10.2; free RAM right after the replies 92 to 216 MB; the Phase 3 thread sweep was flat (4: 9.2, 6: 10.1, 8: 10.1). Reading: the about 9.4 GB that tokens touch (dense parts 1.3 GB, head 0.29 GB, 40 x 191 MB of experts) does not fit in the about 8.3 GB of free RAM, so Windows pages experts in from the SSD.
Method: count how often each expert is picked (`llama-imatrix`, `calib.txt` from `make_calib.py`: Alpaca/Dolly chat, Python stdlib, llama.cpp sources, GSM8K TRAIN, Leipzig English news; no test text), store each expert's rank per layer in a copy of part 1 (`gguf_add_expert_rank.py`, part 2 hard-linked, unchanged), and let patch v4 (`apply_patch_qwen4mask.py`) drop every expert of rank >= K when `LLAMA_EXPERT_KEEP=K` is set. The router then picks its 8 experts from the K kept ones; nothing else changes. CALCULATED hot set: K = 192: about 7.5 GB, K = 160: about 6.5 GB, K = 128: about 5.5 GB.
Steps: (1) pilot chats at K = 256 (off), 192, 160, 128, plain and MTP 2; (2) the formal chat run (rule below) for the fastest K whose quality passes the check in (3) or, if none passes, for the fastest K, reported as "changes answers".
- Quality check (3): same top token and mean KL on the project's KL text (12 chunks, base = the same ranked file with masking off), and the 30-question GSM8K part against the unmasked model. A K "passes" if same top >= 90% and GSM8K is within 3 of the unmasked score. Both numbers are reported with every Qwen4 speed.
- The target counts as reached only by rule G (every round's mean and the overall mean >= 20.0), stated together with K and its quality numbers.
